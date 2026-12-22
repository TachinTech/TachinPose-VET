package lerobot

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math"
)

//go:embed soma_rig.json
var somaRigJSON []byte

//go:embed soma_attachment_bindings.json
var somaAttachmentJSON []byte

const SOMAAttachmentModel = "soma033-joint-skin-v2"

type somaAttachmentSide struct {
	Rotations   [16][3][3]float64 `json:"joint_to_patch_rotation"`
	Translation [16][3]float64    `json:"joint_to_patch_translation_m"`
}
type somaAttachmentBindings struct {
	Model        string             `json:"model"`
	JointIndices [16]int            `json:"soma_joint_indices"`
	Left         somaAttachmentSide `json:"left"`
	Right        somaAttachmentSide `json:"right"`
}

var somaAttachments = func() somaAttachmentBindings {
	var bindings somaAttachmentBindings
	if err := json.Unmarshal(somaAttachmentJSON, &bindings); err != nil {
		panic(err)
	}
	if bindings.Model != SOMAAttachmentModel {
		panic("SOMA attachment model mismatch")
	}
	return bindings
}()

type somaRigSide struct {
	Parents []int           `json:"parents"`
	Orient  [][3][3]float64 `json:"orient"`
}

var somaRigs = func() [2]somaRigSide {
	var sides map[string]somaRigSide
	if err := json.Unmarshal(somaRigJSON, &sides); err != nil {
		panic(err)
	}
	return [2]somaRigSide{sides["left"], sides["right"]}
}()

// The binary skeleton keeps the release 1.5 anatomical21 order; its anchor
// translations come directly from the corresponding native SOMA25 points.
var anatomicalToSOMA = [21]int{0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24}

func mul3(a, b [3][3]float64) (c [3][3]float64) {
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			for k := 0; k < 3; k++ {
				c[i][j] += a[i][k] * b[k][j]
			}
		}
	}
	return
}
func transpose3(a [3][3]float64) (b [3][3]float64) {
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			b[i][j] = a[j][i]
		}
	}
	return
}

// somaGlobalRotations mirrors SOMA-X 0.3.3 apply_joint_orient_local + FK.
// Both physical sides have separate T-pose bases. No second hand mirroring.
func somaGlobalRotations(local [25][3][3]float64, hand int) (global [25][3][3]float64) {
	rig := somaRigs[hand]
	for j := 0; j < 25; j++ {
		parent := rig.Parents[j]
		oriented := mul3(mul3(transpose3(rig.Orient[parent]), local[j]), rig.Orient[j])
		if j == 0 {
			global[j] = oriented
		} else {
			global[j] = mul3(global[parent], oriented)
		}
	}
	return
}

// AttachmentRotations binds each skin slot directly to its SOMA global joint
// rotation followed by a constant joint-to-patch rotation from the neutral rig.
// The joint index mapping and local correction are fixed for each physical side;
// neither wrist_xf nor per-frame bone directions define the attachment axes.
func (w WorldPoseBundle) AttachmentRotations(hand, frame int) (out [16][3][3]float32, err error) {
	if !w.wp.soma15 {
		return w.Rotmats(hand, frame), nil
	}
	if !w.HandValid(hand, frame) {
		return out, nil
	}
	flat := flattenHand(w.wp.extraFloats["soma_local_rotations"], hand, frame)
	var local [25][3][3]float64
	for j := 0; j < 25; j++ {
		for r := 0; r < 3; r++ {
			for c := 0; c < 3; c++ {
				local[j][r][c] = float64(flat[j*9+r*3+c])
			}
		}
	}
	native := somaGlobalRotations(local, hand)
	calib := w.StaticCalib()
	camRig := toMatrix4Flat(calib["T_cam0_rig"])
	if len(camRig) != 16 {
		return out, fmt.Errorf("SOMA attachment requires T_cam0_rig")
	}
	var cameraR [3][3]float64
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			cameraR[r][c] = camRig[r*4+c]
		}
	}
	corrections := somaAttachments.Left.Rotations
	if hand == 1 {
		corrections = somaAttachments.Right.Rotations
	}
	for slot, joint := range somaAttachments.JointIndices {
		// R_rig_patch = R_rig_cam0 * R_cam0_joint * R_joint_patch.
		basis := mul3(mul3(cameraR, native[joint]), corrections[slot])
		for r := 0; r < 3; r++ {
			for c := 0; c < 3; c++ {
				out[slot][r][c] = float32(basis[r][c])
			}
		}
	}
	return out, nil
}

func toMatrix4Flat(value any) []float64 {
	switch v := value.(type) {
	case []float64:
		return v
	case []any:
		var out []float64
		for _, x := range v {
			if row, ok := x.([]any); ok {
				for _, a := range row {
					if f, ok := a.(float64); ok {
						out = append(out, f)
					}
				}
			} else if f, ok := x.(float64); ok {
				out = append(out, f)
			}
		}
		return out
	default:
		return nil
	}
}
func (w WorldPoseBundle) IsSOMA15() bool               { return w.wp.soma15 }
func (w WorldPoseBundle) HasAttachmentRotations() bool { return w.wp.soma15 || w.HasRotmats() }

func (wp *worldPoseData) populateAttachmentArrays() error {
	n := wp.joints.shape[1]
	data := make([]float32, 2*n*16*9)
	for i := range data {
		data[i] = float32(math.NaN())
	}
	bundle := WorldPoseBundle{wp: *wp}
	for side := 0; side < 2; side++ {
		for frame := 0; frame < n; frame++ {
			if !bundle.HandValid(side, frame) {
				continue
			}
			basis, err := bundle.AttachmentRotations(side, frame)
			if err != nil {
				return err
			}
			offset := (side*n + frame) * 16 * 9
			for j := 0; j < 16; j++ {
				for r := 0; r < 3; r++ {
					for c := 0; c < 3; c++ {
						data[offset+j*9+r*3+c] = basis[j][r][c]
					}
				}
			}
		}
	}
	wp.extraFloats["skin_attachment"] = floatArray{shape: []int{2, n, 16, 3, 3}, data: data}
	return nil
}

func SOMAAttachmentMetadata() map[string]any {
	var metadata map[string]any
	if err := json.Unmarshal(somaAttachmentJSON, &metadata); err != nil {
		panic(err)
	}
	return metadata
}
