package tactile

import (
	"fmt"
	"strings"

	"codeberg.org/sbinet/npyio/npz"
)

const alignFPS = 30

type interpPoint struct {
	v           float64
	extrapLeft  bool
	extrapRight bool
	i0          int
	frac        float64
}

// buildInterpPlan maps each target time onto tsCrop (both sorted ascending).
// Uses a two-pointer scan: O(len(x)+len(xnew)) when xnew is non-decreasing.
func buildInterpPlan(x, xnew []float64) []interpPoint {
	plan := make([]interpPoint, len(xnew))
	if len(x) == 0 {
		for i, v := range xnew {
			plan[i] = interpPoint{v: v, extrapLeft: true}
		}
		return plan
	}
	n := len(x) - 1
	j := 0
	for i, v := range xnew {
		switch {
		case v < x[0]:
			plan[i] = interpPoint{v: v, extrapLeft: true}
		case v > x[n]:
			plan[i] = interpPoint{v: v, extrapRight: true}
		default:
			for j < n && x[j+1] < v {
				j++
			}
			denom := x[j+1] - x[j]
			frac := 0.0
			if denom != 0 {
				frac = (v - x[j]) / denom
			}
			plan[i] = interpPoint{v: v, i0: j, frac: frac}
		}
	}
	return plan
}

func npzEntryName(keys []string, base string) string {
	want := base + ".npy"
	for _, k := range keys {
		if k == want || k == base || strings.TrimSuffix(k, ".npy") == base {
			return k
		}
	}
	return ""
}

func shouldAlignTactileArray(base string) bool {
	return strings.HasPrefix(base, "tactile") || strings.HasPrefix(base, "tf_tactile")
}

func productInts(dims []int) int {
	if len(dims) == 0 {
		return 1
	}
	p := 1
	for _, d := range dims {
		p *= d
	}
	return p
}

func readNPZTimestamps(r *npz.Reader, entry string) ([]float64, error) {
	hdr := r.Header(entry)
	if hdr == nil {
		return nil, fmt.Errorf("header not found: %s", entry)
	}
	if len(hdr.Descr.Shape) != 1 {
		return nil, fmt.Errorf("%s timestamps should be 1D", entry)
	}

	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		return f64, nil
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil {
		out := make([]float64, len(i64))
		for i, v := range i64 {
			out[i] = float64(v)
		}
		return out, nil
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		out := make([]float64, len(f32))
		for i, v := range f32 {
			out[i] = float64(v)
		}
		return out, nil
	}
	return nil, fmt.Errorf("unsupported timestamps type: %s", entry)
}

func loadNPZ(path string) (timestamps []float64, arrays map[string]npzArray, err error) {
	r, err := npz.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer r.Close()

	tsName := npzEntryName(r.Keys(), "timestamps")
	if tsName == "" {
		return nil, nil, fmt.Errorf("%s missing timestamps", path)
	}
	timestamps, err = readNPZTimestamps(r, tsName)
	if err != nil {
		return nil, nil, err
	}

	arrays = make(map[string]npzArray)
	for _, entry := range r.Keys() {
		base := strings.TrimSuffix(entry, ".npy")
		if base == "timestamps" || isADMatrix(base) {
			continue
		}
		arr, err := readNPZArray(r, entry)
		if err != nil {
			return nil, nil, err
		}
		if len(arr.shape) == 0 || arr.shape[0] != len(timestamps) {
			return nil, nil, fmt.Errorf("%s array %s shape mismatch", path, base)
		}
		arrays[base] = arr
	}
	return timestamps, arrays, nil
}
