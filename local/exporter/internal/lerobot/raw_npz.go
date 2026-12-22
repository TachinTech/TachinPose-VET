package lerobot

import (
	"fmt"

	"codeberg.org/sbinet/npyio/npz"
)

type rawNPZDType uint8

const (
	rawNPZFloat32 rawNPZDType = iota
	rawNPZFloat64
	rawNPZInt32
	rawNPZInt64
)

type rawNPZArray struct {
	shape []int
	dtype rawNPZDType
	data  any // flat row-major: []float32 | []float64 | []int32 | []int64
}

func (a rawNPZArray) valid() bool {
	return a.data != nil
}

func readRawNPZArray(r *npz.Reader, key string) (rawNPZArray, error) {
	entry := findEntry(r, key)
	if entry == "" {
		return rawNPZArray{}, fmt.Errorf("missing key %s", key)
	}
	hdr := r.Header(entry)
	if hdr == nil {
		return rawNPZArray{}, fmt.Errorf("missing header %s", entry)
	}
	shape := append([]int(nil), hdr.Descr.Shape...)

	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		return rawNPZArray{shape: shape, dtype: rawNPZFloat32, data: f32}, nil
	}
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		return rawNPZArray{shape: shape, dtype: rawNPZFloat64, data: f64}, nil
	}
	var i32 []int32
	if err := r.Read(entry, &i32); err == nil {
		return rawNPZArray{shape: shape, dtype: rawNPZInt32, data: i32}, nil
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil {
		return rawNPZArray{shape: shape, dtype: rawNPZInt64, data: i64}, nil
	}
	return rawNPZArray{}, fmt.Errorf("unsupported array type: %s", entry)
}

func rawNPZToWriteValue(a rawNPZArray) (any, error) {
	if !a.valid() {
		return nil, fmt.Errorf("empty raw npz array")
	}
	switch a.dtype {
	case rawNPZFloat32:
		return nestRawFlat(a.data.([]float32), a.shape)
	case rawNPZFloat64:
		return nestRawFlat(a.data.([]float64), a.shape)
	case rawNPZInt32:
		return nestRawFlat(a.data.([]int32), a.shape)
	case rawNPZInt64:
		return nestRawFlat(a.data.([]int64), a.shape)
	default:
		return nil, fmt.Errorf("unsupported raw npz dtype")
	}
}

func emptyRawNPZWriteValue(dtype rawNPZDType) any {
	switch dtype {
	case rawNPZInt32:
		return []int32{}
	case rawNPZFloat32:
		return []float32{}
	case rawNPZFloat64:
		return []float64{}
	case rawNPZInt64:
		return []int64{}
	default:
		return []int32{}
	}
}

func nestRawFlat[T float32 | float64 | int32 | int64](flat []T, shape []int) (any, error) {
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
		v, _, err := buildRawNested(flat, shape, 0)
		return v, err
	}
}

func buildRawNested[T float32 | float64 | int32 | int64](flat []T, shape []int, offset int) (any, int, error) {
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
		v, next, err := buildRawNested(flat, rest, pos)
		if err != nil {
			return nil, 0, err
		}
		out[i] = v
		pos = next
	}
	return out, pos, nil
}
