package tactile

import (
	"fmt"

	"codeberg.org/sbinet/npyio/npz"
)

func readNPZWriteValuePreserve(r *npz.Reader, entry string) (any, error) {
	hdr := r.Header(entry)
	if hdr == nil {
		return nil, fmt.Errorf("header not found: %s", entry)
	}
	shape := append([]int(nil), hdr.Descr.Shape...)

	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		return nestPreservedFlat(f32, shape)
	}
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		return nestPreservedFlat(f64, shape)
	}
	var i32 []int32
	if err := r.Read(entry, &i32); err == nil {
		return nestPreservedFlat(i32, shape)
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil {
		return nestPreservedFlat(i64, shape)
	}

	return nil, fmt.Errorf("unsupported array type: %s", entry)
}

func nestPreservedFlat[T float32 | float64 | int32 | int64](flat []T, shape []int) (any, error) {
	if len(shape) == 0 {
		if len(flat) == 1 {
			return flat[0], nil
		}
		return flat, nil
	}
	switch len(shape) {
	case 1:
		out := make([]T, shape[0])
		copy(out, flat)
		return out, nil
	case 2:
		n, d := shape[0], shape[1]
		out := make([][]T, n)
		for i := 0; i < n; i++ {
			out[i] = flat[i*d : (i+1)*d]
		}
		return out, nil
	case 3:
		n, d1, d2 := shape[0], shape[1], shape[2]
		out := make([][][]T, n)
		slice := d1 * d2
		for i := 0; i < n; i++ {
			out[i] = make([][]T, d1)
			for j := 0; j < d1; j++ {
				out[i][j] = flat[i*slice+j*d2 : i*slice+(j+1)*d2]
			}
		}
		return out, nil
	default:
		v, _, err := buildPreservedNested(flat, shape, 0)
		return v, err
	}
}

func buildPreservedNested[T float32 | float64 | int32 | int64](flat []T, shape []int, offset int) (any, int, error) {
	if len(shape) == 1 {
		n := shape[0]
		out := make([]T, n)
		copy(out, flat[offset:offset+n])
		return out, offset + n, nil
	}
	n := shape[0]
	rest := shape[1:]
	out := make([]any, n)
	pos := offset
	for i := 0; i < n; i++ {
		v, next, err := buildPreservedNested(flat, rest, pos)
		if err != nil {
			return nil, 0, err
		}
		out[i] = v
		pos = next
	}
	return out, pos, nil
}
