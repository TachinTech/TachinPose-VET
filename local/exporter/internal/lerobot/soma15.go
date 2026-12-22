package lerobot

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"

	"codeberg.org/sbinet/npyio/npz"
	"github.com/parquet-go/parquet-go"
)

const soma15Schema = "tachin-worldpose-soma-v1.5"

// Keep SOMA parameters under their native names. They are not legacy rotmats:
// rotation 0 is a cam0 root orientation; the remaining 24 are local rotations.
var soma15HandShapes = map[string][]int{
	"wrist_xf": {4, 4}, "T_rig_wrist": {4, 4}, "T_cam0_wrist": {4, 4}, "T_world_wrist": {4, 4},
	"joints_rig": {21, 3}, "joints_cam0": {21, 3}, "joints_world": {21, 3}, "joints25_cam0": {25, 3},
	"soma_local_rotations": {25, 3, 3}, "soma_identity": {5}, "soma_scale": {27},
}
var soma15FrameShapes = map[string][]int{"T_world_body": {4, 4}, "T_world_cam0": {4, 4}}

func (wp *worldPoseData) loadSOMA15(r *npz.Reader) error {
	schema := readStringAny(r, "schema")
	wp.soma15 = schema == soma15Schema
	if !wp.soma15 {
		return nil
	}
	if readStringAny(r, "joints_frame") != "rig" || readStringAny(r, "units") != "meters" {
		return fmt.Errorf("1.5 WorldPose requires rig frame and meters")
	}
	n := wp.joints.shape[1]
	if findEntry(r, "valid") == "" {
		return fmt.Errorf("1.5 WorldPose requires valid[2,N]")
	}
	wp.extraFloats = map[string]floatArray{}
	for key, tail := range soma15HandShapes {
		arr, err := readFloatArray(r, key, true)
		if err != nil {
			return err
		}
		want := append([]int{2, n}, tail...)
		if !reflect.DeepEqual(arr.shape, want) {
			return fmt.Errorf("invalid %s shape %v, want %v", key, arr.shape, want)
		}
		wp.extraFloats[key] = arr
	}
	for key, tail := range soma15FrameShapes {
		arr, err := readFloatArray(r, key, true)
		if err != nil {
			return err
		}
		want := append([]int{n}, tail...)
		if !reflect.DeepEqual(arr.shape, want) {
			return fmt.Errorf("invalid %s shape %v, want %v", key, arr.shape, want)
		}
		wp.extraFloats[key] = arr
	}
	var err error
	wp.slamValid, err = readBoolArray(r, "slam_valid", true)
	if err != nil {
		return err
	}
	if !reflect.DeepEqual(wp.slamValid.shape, []int{n}) {
		return fmt.Errorf("invalid slam_valid shape %v", wp.slamValid.shape)
	}
	entry := findEntry(r, "timestamp_ns")
	if entry == "" {
		entry = findEntry(r, "timestamps_ns")
	}
	if entry == "" {
		return fmt.Errorf("missing timestamp_ns")
	}
	if err := r.Read(entry, &wp.timestampNS); err != nil {
		return fmt.Errorf("timestamp_ns must be int64: %w", err)
	}
	if len(wp.timestampNS) != n {
		return fmt.Errorf("timestamp_ns length does not match joints")
	}
	for i := 1; i < n; i++ {
		if wp.timestampNS[i] <= wp.timestampNS[i-1] {
			return fmt.Errorf("timestamp_ns must be strictly increasing")
		}
	}
	return nil
}

func (wp worldPoseData) poseExtraRow(frame int) map[string]any {
	if !wp.soma15 {
		return nil
	}
	row := map[string]any{}
	for key, arr := range wp.extraFloats {
		var flat []float32
		if isPoseHandArray(key) {
			flat = append(flattenHand(arr, 0, frame), flattenHand(arr, 1, frame)...)
		} else {
			flat = flattenFrame(arr, frame)
		}
		row["observation."+key] = float32PtrSlice(flat)
	}
	row["observation.slam_valid"] = boolPtrSlice([]bool{wp.slamValid.data[frame]})
	row["observation.timestamp_ns"] = ptrI64(wp.timestampNS[frame])
	return row
}

func (wp worldPoseData) addPoseFeatures(features map[string]any) {
	if !wp.soma15 {
		return
	}
	for _, key := range []string{rotmatsLeftKey, rotmatsRightKey, handDetConfKey, handVisConfKey} {
		delete(features, key)
	}
	for key, arr := range wp.extraFloats {
		dim := flatDim(arr.shape[1:])
		if isPoseHandArray(key) {
			dim = 2 * flatDim(arr.shape[2:])
		}
		features["observation."+key] = map[string]any{"dtype": "float32", "shape": []int{dim}, "names": nil}
	}
	features["observation.slam_valid"] = map[string]any{"dtype": "bool", "shape": []int{1}, "names": nil}
	features["observation.timestamp_ns"] = map[string]any{"dtype": "int64", "shape": []int{1}, "names": nil}
}

func poseValueNode(value any) parquet.Node {
	switch value.(type) {
	case []*bool:
		return optionalBoolListNode()
	case []*int64:
		return optionalIntListNode()
	case *int64:
		return parquet.Optional(parquet.Leaf(parquet.Int64Type))
	case []*float32:
		return optionalFloatListNode()
	default:
		return optionalDoubleListNode()
	}
}

func (wp worldPoseData) poseParquetSchema(base *parquet.Schema) *parquet.Schema {
	group := parquet.Group{}
	for _, field := range base.Fields() {
		switch field.Name() {
		case rotmatsLeftKey, rotmatsRightKey, handDetConfKey, handVisConfKey:
			continue
		}
		group[field.Name()] = field
	}
	for key, value := range wp.poseExtraRow(0) {
		group[key] = poseValueNode(value)
	}
	return parquet.NewSchema("schema", group)
}

func (wp worldPoseData) addPoseStats(stats map[string]FeatureStats, frames []int) error {
	for key, arr := range wp.extraFloats {
		rows := make([][]float64, len(frames))
		for i, frame := range frames {
			var flat []float32
			if isPoseHandArray(key) {
				flat = append(flattenHand(arr, 0, frame), flattenHand(arr, 1, frame)...)
			} else {
				flat = flattenFrame(arr, frame)
			}
			rows[i] = make([]float64, len(flat))
			for j, v := range flat {
				rows[i][j] = float64(v)
			}
		}
		stats["observation."+key] = finiteColumnStats(rows)
	}
	validRows := make([][]bool, len(frames))
	for i, frame := range frames {
		validRows[i] = []bool{wp.slamValid.data[frame]}
	}
	var err error
	stats["observation.slam_valid"], err = computeBoolFeatureStats(validRows)
	// Absolute timestamps stay int64 in data, including exact stats extrema.
	stamps := make([]int64, len(frames))
	for i, frame := range frames {
		stamps[i] = wp.timestampNS[frame]
	}
	tsStats, tsErr := computeScalarIntFeatureStats(stamps)
	if tsErr != nil {
		return tsErr
	}
	tsStats.Min = []int64{stamps[0]}
	tsStats.Max = []int64{stamps[len(stamps)-1]}
	stats["observation.timestamp_ns"] = tsStats
	return err
}

// Missing measurements never become zero samples. Count is per component;
// components with no observations have NaN stats (JSON writes null).
func finiteColumnStats(rows [][]float64) FeatureStats {
	dim := len(rows[0])
	values := map[string][]float64{}
	for _, key := range []string{"min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"} {
		values[key] = make([]float64, dim)
	}
	counts := make([]int64, dim)
	for j := 0; j < dim; j++ {
		col := make([]float64, 0, len(rows))
		for _, row := range rows {
			if !math.IsNaN(row[j]) && !math.IsInf(row[j], 0) {
				col = append(col, row[j])
			}
		}
		counts[j] = int64(len(col))
		if len(col) == 0 {
			for _, v := range values {
				v[j] = math.NaN()
			}
			continue
		}
		sort.Float64s(col)
		values["min"][j] = col[0]
		values["max"][j] = col[len(col)-1]
		mean := 0.0
		for _, v := range col {
			mean += v / float64(len(col))
		}
		values["mean"][j] = mean
		variance := 0.0
		for _, v := range col {
			variance += (v - mean) * (v - mean) / float64(len(col))
		}
		values["std"][j] = math.Sqrt(variance)
		for i, key := range []string{"q01", "q10", "q50", "q90", "q99"} {
			pos := defaultQuantiles[i] * float64(len(col)-1)
			lo := int(pos)
			hi := int(math.Ceil(pos))
			values[key][j] = col[lo] + (col[hi]-col[lo])*(pos-float64(lo))
		}
	}
	return FeatureStats{Min: values["min"], Max: values["max"], Mean: values["mean"], Std: values["std"], Count: counts, Q01: values["q01"], Q10: values["q10"], Q50: values["q50"], Q90: values["q90"], Q99: values["q99"]}
}

func isPoseHandArray(key string) bool {
	_, ok := soma15HandShapes[key]
	return ok || key == "skin_attachment"
}

func verifySOMA15Metadata(inputDir, worldPosePath string, frames int) error {
	metaFile, err := os.Open(filepath.Join(inputDir, "infer_meta.json"))
	if err != nil {
		return fmt.Errorf("1.5 infer_meta.json: %w", err)
	}
	defer metaFile.Close()
	var meta struct {
		Schema string `json:"schema"`
		Frames int    `json:"n_frames"`
		SHA256 string `json:"worldpose_sha256"`
	}
	if err := json.NewDecoder(io.LimitReader(metaFile, 4<<20)).Decode(&meta); err != nil {
		return err
	}
	if meta.Schema != "tachin-infer-meta-v1.5" || meta.Frames != frames {
		return fmt.Errorf("1.5 inference metadata schema/frame count mismatch")
	}
	f, err := os.Open(worldPosePath)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	if !strings.EqualFold(hex.EncodeToString(h.Sum(nil)), meta.SHA256) {
		return fmt.Errorf("1.5 WorldPose SHA256 does not match infer_meta.json")
	}
	return nil
}
