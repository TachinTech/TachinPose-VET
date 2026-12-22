package lerobot

import (
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"codeberg.org/sbinet/npyio/npz"
)

const (
	egoIMUKey = "observation.ego_imu"

	emfFTPosLeftKey    = "observation.emf_fingertip_pos_left"
	emfFTPosRightKey   = "observation.emf_fingertip_pos_right"
	emfFTQuatLeftKey   = "observation.emf_fingertip_quat_left"
	emfFTQuatRightKey  = "observation.emf_fingertip_quat_right"
	emfFTValidLeftKey  = "observation.emf_fingertip_valid_left"
	emfFTValidRightKey = "observation.emf_fingertip_valid_right"
	emfSkPosLeftKey    = "observation.emf_skeleton_pos_left"
	emfSkPosRightKey   = "observation.emf_skeleton_pos_right"
	emfSkQuatLeftKey   = "observation.emf_skeleton_quat_left"
	emfSkQuatRightKey  = "observation.emf_skeleton_quat_right"
	emfSkValidLeftKey  = "observation.emf_skeleton_valid_left"
	emfSkValidRightKey = "observation.emf_skeleton_valid_right"
)

type emfFingertipAligned struct {
	pos   []float32 // [T*15]
	quat  []float32 // [T*20]
	valid []bool    // [T*5]
	T     int
}

type emfSkeletonAligned struct {
	pos   []float32 // [T*75]
	quat  []float32 // [T*100]
	valid []bool    // [T]
	T     int
}

type emfEpisodeData struct {
	ftLeft  *emfFingertipAligned
	ftRight *emfFingertipAligned
	skLeft  *emfSkeletonAligned
	skRight *emfSkeletonAligned
}

func detectGloveModel(inputDir, override string) string {
	if strings.EqualFold(strings.TrimSpace(override), "pro") {
		return "pro"
	}
	if strings.EqualFold(strings.TrimSpace(override), "standard") {
		return "standard"
	}
	candidates := []string{
		"emf_fingertips_left_aligned.npz",
		"emf_fingertips_right_aligned.npz",
		"emf_skeleton_left_aligned.npz",
		"emf_skeleton_right_aligned.npz",
	}
	for _, name := range candidates {
		if _, err := os.Stat(filepath.Join(inputDir, name)); err == nil {
			return "pro"
		}
	}
	return "standard"
}

func loadAlignedEgoIMU(path string, n int) ([][]float32, error) {
	out := make([][]float32, n)
	for i := range out {
		out[i] = make([]float32, 6)
	}
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return out, nil
		}
		return nil, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	rows, err := r.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(rows) < 2 {
		return out, nil
	}
	headers := rows[0]
	idx := map[string]int{}
	for i, h := range headers {
		idx[strings.TrimSpace(h)] = i
	}
	cols := []string{"gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"}
	colIdx := make([]int, 6)
	for i, name := range cols {
		j, ok := idx[name]
		if !ok {
			alt := map[string]string{"gyro_x": "gx", "gyro_y": "gy", "gyro_z": "gz", "accel_x": "ax", "accel_y": "ay", "accel_z": "az"}
			j, ok = idx[alt[name]]
			if !ok {
				return nil, fmt.Errorf("%s missing column %s", path, name)
			}
		}
		colIdx[i] = j
	}
	dataRows := rows[1:]
	limit := n
	if len(dataRows) < limit {
		limit = len(dataRows)
	}
	for i := 0; i < limit; i++ {
		row := dataRows[i]
		for c := 0; c < 6; c++ {
			j := colIdx[c]
			if j >= len(row) {
				continue
			}
			v, err := strconv.ParseFloat(strings.TrimSpace(row[j]), 64)
			if err != nil {
				continue
			}
			out[i][c] = float32(v)
		}
	}
	return out, nil
}

func loadEMFEpisode(inputDir string) (*emfEpisodeData, error) {
	ftL, err := loadEmfFingertipsAligned(filepath.Join(inputDir, "emf_fingertips_left_aligned.npz"))
	if err != nil {
		return nil, err
	}
	ftR, err := loadEmfFingertipsAligned(filepath.Join(inputDir, "emf_fingertips_right_aligned.npz"))
	if err != nil {
		return nil, err
	}
	skL, err := loadEmfSkeletonAligned(filepath.Join(inputDir, "emf_skeleton_left_aligned.npz"))
	if err != nil {
		return nil, err
	}
	skR, err := loadEmfSkeletonAligned(filepath.Join(inputDir, "emf_skeleton_right_aligned.npz"))
	if err != nil {
		return nil, err
	}
	return &emfEpisodeData{ftLeft: ftL, ftRight: ftR, skLeft: skL, skRight: skR}, nil
}

func loadEmfFingertipsAligned(path string) (*emfFingertipAligned, error) {
	r, err := npz.Open(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	pos, err := readFlatF32(r, "positions_m", 15)
	if err != nil {
		return nil, err
	}
	quat, err := readFlatF32(r, "quaternions_xyzw", 20)
	if err != nil {
		return nil, err
	}
	valid, err := readFlatBool(r, "valid", 5)
	if err != nil {
		return nil, err
	}
	t := len(pos) / 15
	return &emfFingertipAligned{pos: pos, quat: quat, valid: valid, T: t}, nil
}

func loadEmfSkeletonAligned(path string) (*emfSkeletonAligned, error) {
	r, err := npz.Open(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	pos, err := readFlatF32(r, "positions_m", 75)
	if err != nil {
		return nil, err
	}
	quat, err := readFlatF32(r, "orientations_local_xyzw", 100)
	if err != nil {
		return nil, err
	}
	valid, err := readFlatBool(r, "valid", 1)
	if err != nil {
		return nil, err
	}
	t := len(pos) / 75
	return &emfSkeletonAligned{pos: pos, quat: quat, valid: valid, T: t}, nil
}

func readFlatF32(r *npz.Reader, key string, perFrame int) ([]float32, error) {
	entry := findNPZEntry(r, key)
	if entry == "" {
		return nil, fmt.Errorf("missing %s", key)
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		if perFrame > 0 && len(f32)%perFrame != 0 {
			return nil, fmt.Errorf("%s length %d not divisible by %d", key, len(f32), perFrame)
		}
		return f32, nil
	}
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		if perFrame > 0 && len(f64)%perFrame != 0 {
			return nil, fmt.Errorf("%s length %d not divisible by %d", key, len(f64), perFrame)
		}
		out := make([]float32, len(f64))
		for i, v := range f64 {
			out[i] = float32(v)
		}
		return out, nil
	}
	return nil, fmt.Errorf("cannot read %s", key)
}

func readFlatBool(r *npz.Reader, key string, perFrame int) ([]bool, error) {
	entry := findNPZEntry(r, key)
	if entry == "" {
		return nil, fmt.Errorf("missing %s", key)
	}
	var b []bool
	if err := r.Read(entry, &b); err == nil {
		if perFrame > 0 && len(b)%perFrame != 0 {
			return nil, fmt.Errorf("%s length %d not divisible by %d", key, len(b), perFrame)
		}
		return b, nil
	}
	var u8 []uint8
	if err := r.Read(entry, &u8); err == nil {
		out := make([]bool, len(u8))
		for i, v := range u8 {
			out[i] = v != 0
		}
		return out, nil
	}
	return nil, fmt.Errorf("cannot read %s", key)
}

func findNPZEntry(r *npz.Reader, base string) string {
	want := base + ".npy"
	for _, k := range r.Keys() {
		if k == want || k == base {
			return k
		}
	}
	return ""
}

func sliceFTPos(d *emfFingertipAligned, frameIdx int) []float32 {
	if d == nil || frameIdx < 0 || frameIdx >= d.T {
		return make([]float32, 15)
	}
	return append([]float32(nil), d.pos[frameIdx*15:(frameIdx+1)*15]...)
}

func sliceFTQuat(d *emfFingertipAligned, frameIdx int) []float32 {
	if d == nil || frameIdx < 0 || frameIdx >= d.T {
		return make([]float32, 20)
	}
	return append([]float32(nil), d.quat[frameIdx*20:(frameIdx+1)*20]...)
}

func sliceFTValid(d *emfFingertipAligned, frameIdx int) []bool {
	if d == nil || frameIdx < 0 || frameIdx >= d.T {
		return make([]bool, 5)
	}
	return append([]bool(nil), d.valid[frameIdx*5:(frameIdx+1)*5]...)
}

func sliceSkPos(d *emfSkeletonAligned, frameIdx int) []float32 {
	if d == nil || frameIdx < 0 || frameIdx >= d.T {
		return make([]float32, 75)
	}
	return append([]float32(nil), d.pos[frameIdx*75:(frameIdx+1)*75]...)
}

func sliceSkQuat(d *emfSkeletonAligned, frameIdx int) []float32 {
	if d == nil || frameIdx < 0 || frameIdx >= d.T {
		return make([]float32, 100)
	}
	return append([]float32(nil), d.quat[frameIdx*100:(frameIdx+1)*100]...)
}

func sliceSkValid(d *emfSkeletonAligned, frameIdx int) []bool {
	if d == nil || frameIdx < 0 || frameIdx >= d.T {
		return []bool{false}
	}
	return []bool{d.valid[frameIdx]}
}

func copySidecarIfExists(inputDir, metaDir, name string) {
	src := filepath.Join(inputDir, name)
	if _, err := os.Stat(src); err == nil {
		_ = copyFile(src, filepath.Join(metaDir, name))
	}
}
