package emf

import (
	"encoding/json"
	"fmt"
	"os"

	"codeberg.org/sbinet/npyio/npz"
)

const (
	numFingers = 5
)

// Fingertips holds one-hand EMF fingertip timeseries (host clock, mm / xyzw).
type Fingertips struct {
	TimestampsSec []float64 // received_timestamp_sec
	PositionsMM   []float64 // flat [N*5*3]
	QuatsXYZW     []float64 // flat [N*5*4]
	Valid         []bool    // flat [N*5]
	MetadataJSON  string
	N             int
}

// LoadFingertips loads an emf_fingertips_*.npz file.
func LoadFingertips(path string) (*Fingertips, error) {
	r, err := npz.Open(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()

	ts, err := readFloat64Series(r, "received_timestamp_sec")
	if err != nil {
		return nil, err
	}
	pos, shape, err := readFloat64Array(r, "positions_mm")
	if err != nil {
		return nil, err
	}
	if len(shape) != 3 || shape[0] != len(ts) || shape[1] != numFingers || shape[2] != 3 {
		return nil, fmt.Errorf("%s positions_mm shape %v want [%d,5,3]", path, shape, len(ts))
	}
	quat, qshape, err := readFloat64Array(r, "quaternions_xyzw")
	if err != nil {
		return nil, err
	}
	if len(qshape) != 3 || qshape[0] != len(ts) || qshape[1] != numFingers || qshape[2] != 4 {
		return nil, fmt.Errorf("%s quaternions_xyzw shape %v want [%d,5,4]", path, qshape, len(ts))
	}
	valid, vshape, err := readBoolArray(r, "valid")
	if err != nil {
		return nil, err
	}
	if len(vshape) != 2 || vshape[0] != len(ts) || vshape[1] != numFingers {
		return nil, fmt.Errorf("%s valid shape %v want [%d,5]", path, vshape, len(ts))
	}
	meta, _ := readStringScalar(r, "metadata_json")
	return &Fingertips{
		TimestampsSec: ts,
		PositionsMM:   pos,
		QuatsXYZW:     quat,
		Valid:         valid,
		MetadataJSON:  meta,
		N:             len(ts),
	}, nil
}

// WindowCrop returns samples in [startSec, endSec]. If empty, keeps the nearest sample to startSec.
func (f *Fingertips) WindowCrop(startSec, endSec float64) *Fingertips {
	if f == nil || f.N == 0 {
		return &Fingertips{}
	}
	idxs := make([]int, 0, f.N)
	for i, t := range f.TimestampsSec {
		if t >= startSec && t <= endSec {
			idxs = append(idxs, i)
		}
	}
	if len(idxs) == 0 {
		idxs = []int{nearestIndex(f.TimestampsSec, startSec)}
	}
	return f.selectRows(idxs)
}

func (f *Fingertips) selectRows(idxs []int) *Fingertips {
	n := len(idxs)
	out := &Fingertips{
		TimestampsSec: make([]float64, n),
		PositionsMM:   make([]float64, n*numFingers*3),
		QuatsXYZW:     make([]float64, n*numFingers*4),
		Valid:         make([]bool, n*numFingers),
		MetadataJSON:  f.MetadataJSON,
		N:             n,
	}
	for oi, i := range idxs {
		out.TimestampsSec[oi] = f.TimestampsSec[i]
		copy(out.PositionsMM[oi*numFingers*3:(oi+1)*numFingers*3], f.PositionsMM[i*numFingers*3:(i+1)*numFingers*3])
		copy(out.QuatsXYZW[oi*numFingers*4:(oi+1)*numFingers*4], f.QuatsXYZW[i*numFingers*4:(i+1)*numFingers*4])
		copy(out.Valid[oi*numFingers:(oi+1)*numFingers], f.Valid[i*numFingers:(i+1)*numFingers])
	}
	return out
}

// WriteRawNPZ writes the fingertips series with original keys/units (mm).
func (f *Fingertips) WriteRawNPZ(path string) error {
	return npz.Write(path, map[string]any{
		"received_timestamp_sec": f.TimestampsSec,
		"positions_mm":           reshape3(f.PositionsMM, f.N, numFingers, 3),
		"quaternions_xyzw":       reshape3(f.QuatsXYZW, f.N, numFingers, 4),
		"valid":                  reshapeBool2(f.Valid, f.N, numFingers),
		"metadata_json":          f.MetadataJSON,
	})
}

// AlignedFingertips is resampled to target timestamps; positions in meters.
type AlignedFingertips struct {
	TimestampsSec []float64
	PositionsM    []float64 // flat [T*5*3] meters
	QuatsXYZW     []float64 // flat [T*5*4]
	Valid         []bool    // flat [T*5]
	MetadataJSON  string
	T             int
}

// AlignToTimestamps linearly interpolates positions, slerps quats, nearest-neighbor valid.
// Targets outside the source time range get valid=false (values still filled).
func (f *Fingertips) AlignToTimestamps(targetTs []float64) *AlignedFingertips {
	tCount := len(targetTs)
	out := &AlignedFingertips{
		TimestampsSec: append([]float64(nil), targetTs...),
		PositionsM:    make([]float64, tCount*numFingers*3),
		QuatsXYZW:     make([]float64, tCount*numFingers*4),
		Valid:         make([]bool, tCount*numFingers),
		MetadataJSON:  f.MetadataJSON,
		T:             tCount,
	}
	if f == nil || f.N == 0 || tCount == 0 {
		return out
	}
	plan := buildInterpPlan(f.TimestampsSec, targetTs)
	tMin, tMax := f.TimestampsSec[0], f.TimestampsSec[f.N-1]
	for finger := 0; finger < numFingers; finger++ {
		posX := make([]float64, f.N)
		posY := make([]float64, f.N)
		posZ := make([]float64, f.N)
		qs := make([][4]float64, f.N)
		valids := make([]bool, f.N)
		for i := 0; i < f.N; i++ {
			base := i*numFingers*3 + finger*3
			posX[i] = f.PositionsMM[base]
			posY[i] = f.PositionsMM[base+1]
			posZ[i] = f.PositionsMM[base+2]
			qbase := i*numFingers*4 + finger*4
			qs[i] = [4]float64{
				f.QuatsXYZW[qbase], f.QuatsXYZW[qbase+1],
				f.QuatsXYZW[qbase+2], f.QuatsXYZW[qbase+3],
			}
			valids[i] = f.Valid[i*numFingers+finger]
		}
		for ti, p := range plan {
			v := targetTs[ti]
			out.PositionsM[ti*numFingers*3+finger*3] = pickScalar(p, f.TimestampsSec, posX, v) / 1000.0
			out.PositionsM[ti*numFingers*3+finger*3+1] = pickScalar(p, f.TimestampsSec, posY, v) / 1000.0
			out.PositionsM[ti*numFingers*3+finger*3+2] = pickScalar(p, f.TimestampsSec, posZ, v) / 1000.0
			q := pickQuat(p, f.TimestampsSec, qs)
			out.QuatsXYZW[ti*numFingers*4+finger*4] = q[0]
			out.QuatsXYZW[ti*numFingers*4+finger*4+1] = q[1]
			out.QuatsXYZW[ti*numFingers*4+finger*4+2] = q[2]
			out.QuatsXYZW[ti*numFingers*4+finger*4+3] = q[3]
			ni := nearestIndex(f.TimestampsSec, v)
			inRange := v >= tMin && v <= tMax
			out.Valid[ti*numFingers+finger] = inRange && valids[ni]
		}
	}
	return out
}

// WriteAlignedNPZ writes meter positions and xyzw quats at target timestamps.
func (a *AlignedFingertips) WriteAlignedNPZ(path string) error {
	return npz.Write(path, map[string]any{
		"timestamps":       a.TimestampsSec,
		"positions_m":      reshape3(a.PositionsM, a.T, numFingers, 3),
		"quaternions_xyzw": reshape3(a.QuatsXYZW, a.T, numFingers, 4),
		"valid":            reshapeBool2(a.Valid, a.T, numFingers),
		"metadata_json":    a.MetadataJSON,
	})
}

func reshape3(flat []float64, a, b, c int) [][][]float64 {
	out := make([][][]float64, a)
	for i := 0; i < a; i++ {
		out[i] = make([][]float64, b)
		for j := 0; j < b; j++ {
			out[i][j] = make([]float64, c)
			copy(out[i][j], flat[(i*b+j)*c:(i*b+j+1)*c])
		}
	}
	return out
}

func reshapeBool2(flat []bool, a, b int) [][]bool {
	out := make([][]bool, a)
	for i := 0; i < a; i++ {
		out[i] = make([]bool, b)
		copy(out[i], flat[i*b:(i+1)*b])
	}
	return out
}

func readFloat64Series(r *npz.Reader, key string) ([]float64, error) {
	entry := findEntry(r, key)
	if entry == "" {
		return nil, fmt.Errorf("missing %s", key)
	}
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		return f64, nil
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		out := make([]float64, len(f32))
		for i, v := range f32 {
			out[i] = float64(v)
		}
		return out, nil
	}
	return nil, fmt.Errorf("cannot read %s as float series", key)
}

func readFloat64Array(r *npz.Reader, key string) ([]float64, []int, error) {
	entry := findEntry(r, key)
	if entry == "" {
		return nil, nil, fmt.Errorf("missing %s", key)
	}
	hdr := r.Header(entry)
	if hdr == nil {
		return nil, nil, fmt.Errorf("header not found: %s", key)
	}
	shape := append([]int(nil), hdr.Descr.Shape...)
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		return f64, shape, nil
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		out := make([]float64, len(f32))
		for i, v := range f32 {
			out[i] = float64(v)
		}
		return out, shape, nil
	}
	return nil, nil, fmt.Errorf("cannot read %s as float array", key)
}

func readBoolArray(r *npz.Reader, key string) ([]bool, []int, error) {
	entry := findEntry(r, key)
	if entry == "" {
		return nil, nil, fmt.Errorf("missing %s", key)
	}
	hdr := r.Header(entry)
	if hdr == nil {
		return nil, nil, fmt.Errorf("header not found: %s", key)
	}
	shape := append([]int(nil), hdr.Descr.Shape...)
	var b []bool
	if err := r.Read(entry, &b); err == nil {
		return b, shape, nil
	}
	// Some writers store bool as uint8 0/1.
	var u8 []uint8
	if err := r.Read(entry, &u8); err == nil {
		out := make([]bool, len(u8))
		for i, v := range u8 {
			out[i] = v != 0
		}
		return out, shape, nil
	}
	return nil, nil, fmt.Errorf("cannot read %s as bool array", key)
}

func readStringScalar(r *npz.Reader, key string) (string, error) {
	entry := findEntry(r, key)
	if entry == "" {
		return "", fmt.Errorf("missing %s", key)
	}
	var s string
	if err := r.Read(entry, &s); err == nil {
		return s, nil
	}
	// Try JSON-looking bytes via interface{}
	var raw any
	if err := r.Read(entry, &raw); err == nil {
		switch v := raw.(type) {
		case string:
			return v, nil
		case []byte:
			return string(v), nil
		default:
			b, _ := json.Marshal(v)
			return string(b), nil
		}
	}
	return "", fmt.Errorf("cannot read %s as string", key)
}

func findEntry(r *npz.Reader, base string) string {
	want := base + ".npy"
	for _, k := range r.Keys() {
		if k == want || k == base {
			return k
		}
	}
	return ""
}

// WriteTempNPZ is a small helper for tests.
func WriteTempNPZ(dir, pattern string, data map[string]any) (string, error) {
	f, err := os.CreateTemp(dir, pattern)
	if err != nil {
		return "", err
	}
	path := f.Name()
	_ = f.Close()
	if err := npz.Write(path, data); err != nil {
		_ = os.Remove(path)
		return "", err
	}
	return path, nil
}
