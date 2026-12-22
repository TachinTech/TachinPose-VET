package tactile

import (
	"fmt"
	"math"

	"codeberg.org/sbinet/npyio/npz"
)

type npzDType uint8

const (
	npzFloat32 npzDType = iota
	npzFloat64
	npzInt64
)

type npzArray struct {
	shape []int
	dtype npzDType
	data  any // flat row-major: []float32 | []float64 | []int64
}

func readNPZArray(r *npz.Reader, entry string) (npzArray, error) {
	hdr := r.Header(entry)
	if hdr == nil {
		return npzArray{}, fmt.Errorf("header not found: %s", entry)
	}
	shape := append([]int(nil), hdr.Descr.Shape...)

	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		return npzArray{shape: shape, dtype: npzFloat64, data: f64}, nil
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		return npzArray{shape: shape, dtype: npzFloat32, data: f32}, nil
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil {
		return npzArray{shape: shape, dtype: npzInt64, data: i64}, nil
	}
	return npzArray{}, fmt.Errorf("unsupported array type: %s", entry)
}

func (a npzArray) valueAt(idx int) float64 {
	switch a.dtype {
	case npzFloat32:
		return float64(a.data.([]float32)[idx])
	case npzFloat64:
		return a.data.([]float64)[idx]
	case npzInt64:
		return float64(a.data.([]int64)[idx])
	default:
		return 0
	}
}

func (a npzArray) setFromFloat64(out any, idx int, v float64) {
	switch a.dtype {
	case npzFloat32:
		out.([]float32)[idx] = float32(v)
	case npzFloat64:
		out.([]float64)[idx] = v
	case npzInt64:
		out.([]int64)[idx] = int64(math.Round(v))
	}
}

func (a npzArray) newFlat(n int) any {
	switch a.dtype {
	case npzFloat32:
		return make([]float32, n)
	case npzFloat64:
		return make([]float64, n)
	case npzInt64:
		return make([]int64, n)
	default:
		return nil
	}
}

func applyTimeMask(arr npzArray, mask []bool) npzArray {
	T := arr.shape[0]
	tail := productInts(arr.shape[1:])
	newT := 0
	for _, m := range mask {
		if m {
			newT++
		}
	}
	out := arr.newFlat(newT * tail)
	dst := 0
	for t := 0; t < T; t++ {
		if !mask[t] {
			continue
		}
		srcOff := t * tail
		switch arr.dtype {
		case npzFloat32:
			copy(out.([]float32)[dst:dst+tail], arr.data.([]float32)[srcOff:srcOff+tail])
		case npzFloat64:
			copy(out.([]float64)[dst:dst+tail], arr.data.([]float64)[srcOff:srcOff+tail])
		case npzInt64:
			copy(out.([]int64)[dst:dst+tail], arr.data.([]int64)[srcOff:srcOff+tail])
		}
		dst += tail
	}
	newShape := append([]int{newT}, arr.shape[1:]...)
	return npzArray{shape: newShape, dtype: arr.dtype, data: out}
}

type alignSegmentContext struct {
	win     alignTimeWindow
	plan    []interpPoint
	n       int
	tLeft   float64
	tRight  float64
	dxLeft  float64
	dxRight float64
}

func buildAlignSegmentContext(npzPath string, tsTac, targetTs []float64) (alignSegmentContext, error) {
	win, err := computeAlignTimeWindow(npzPath, tsTac, targetTs)
	if err != nil {
		return alignSegmentContext{}, err
	}
	return newAlignSegmentContext(win, targetTs), nil
}

func newAlignSegmentContext(win alignTimeWindow, targetTs []float64) alignSegmentContext {
	n := len(win.tsCrop) - 1
	ctx := alignSegmentContext{
		win:  win,
		plan: buildInterpPlan(win.tsCrop, targetTs),
		n:    n,
	}
	if len(win.tsCrop) > 0 {
		ctx.tLeft = win.tsCrop[0]
		ctx.tRight = win.tsCrop[n]
		if n > 0 {
			ctx.dxLeft = win.tsCrop[1] - win.tsCrop[0]
			ctx.dxRight = win.tsCrop[n] - win.tsCrop[n-1]
		}
	}
	return ctx
}

func alignArrayWithContext(ctx alignSegmentContext, arr npzArray) (any, error) {
	tsCrop := ctx.win.tsCrop
	if len(arr.shape) == 1 {
		return align1DWithContext(ctx, arr), nil
	}
	if len(arr.shape) == 0 || arr.shape[0] != len(tsCrop) {
		return nil, fmt.Errorf("cropped array length %d != tsCrop %d", arr.shape[0], len(tsCrop))
	}

	tail := productInts(arr.shape[1:])
	outLen := len(ctx.plan)
	outShape := append([]int{outLen}, arr.shape[1:]...)

	switch arr.dtype {
	case npzFloat32:
		src := arr.data.([]float32)
		res := alignFlatF32(ctx, src, tail, outLen)
		return flatToNPZValue(npzArray{shape: outShape, dtype: npzFloat32, data: res})
	case npzFloat64:
		src := arr.data.([]float64)
		res := alignFlatF64(ctx, src, tail, outLen)
		return flatToNPZValue(npzArray{shape: outShape, dtype: npzFloat64, data: res})
	case npzInt64:
		src := arr.data.([]int64)
		res := alignFlatI64(ctx, src, tail, outLen)
		return flatToNPZValue(npzArray{shape: outShape, dtype: npzInt64, data: res})
	default:
		return nil, fmt.Errorf("unsupported dtype")
	}
}

func alignFlatF64(ctx alignSegmentContext, src []float64, tail, outLen int) []float64 {
	res := make([]float64, outLen*tail)
	n := ctx.n
	slopeLeft := make([]float64, tail)
	slopeRight := make([]float64, tail)
	if n > 0 {
		if ctx.dxLeft != 0 {
			for c := 0; c < tail; c++ {
				slopeLeft[c] = (src[tail+c] - src[c]) / ctx.dxLeft
			}
		}
		if ctx.dxRight != 0 {
			base := (n - 1) * tail
			for c := 0; c < tail; c++ {
				slopeRight[c] = (src[tail+base+c] - src[base+c]) / ctx.dxRight
			}
		}
	}
	for i, p := range ctx.plan {
		rowOff := i * tail
		switch {
		case p.extrapLeft:
			dx := p.v - ctx.tLeft
			for c := 0; c < tail; c++ {
				res[rowOff+c] = src[c] + slopeLeft[c]*dx
			}
		case p.extrapRight:
			base := n * tail
			dx := p.v - ctx.tRight
			for c := 0; c < tail; c++ {
				res[rowOff+c] = src[base+c] + slopeRight[c]*dx
			}
		default:
			off0 := p.i0 * tail
			off1 := (p.i0 + 1) * tail
			inv := 1 - p.frac
			for c := 0; c < tail; c++ {
				res[rowOff+c] = src[off0+c]*inv + src[off1+c]*p.frac
			}
		}
	}
	return res
}

func alignFlatF32(ctx alignSegmentContext, src []float32, tail, outLen int) []float32 {
	res := make([]float32, outLen*tail)
	n := ctx.n
	slopeLeft := make([]float32, tail)
	slopeRight := make([]float32, tail)
	if n > 0 {
		if ctx.dxLeft != 0 {
			invDx := float32(1 / ctx.dxLeft)
			for c := 0; c < tail; c++ {
				slopeLeft[c] = (src[tail+c] - src[c]) * invDx
			}
		}
		if ctx.dxRight != 0 {
			invDx := float32(1 / ctx.dxRight)
			base := (n - 1) * tail
			for c := 0; c < tail; c++ {
				slopeRight[c] = (src[tail+base+c] - src[base+c]) * invDx
			}
		}
	}
	for i, p := range ctx.plan {
		rowOff := i * tail
		switch {
		case p.extrapLeft:
			dx := float32(p.v - ctx.tLeft)
			for c := 0; c < tail; c++ {
				res[rowOff+c] = src[c] + slopeLeft[c]*dx
			}
		case p.extrapRight:
			base := n * tail
			dx := float32(p.v - ctx.tRight)
			for c := 0; c < tail; c++ {
				res[rowOff+c] = src[base+c] + slopeRight[c]*dx
			}
		default:
			off0 := p.i0 * tail
			off1 := (p.i0 + 1) * tail
			inv := float32(1 - p.frac)
			frac := float32(p.frac)
			for c := 0; c < tail; c++ {
				res[rowOff+c] = src[off0+c]*inv + src[off1+c]*frac
			}
		}
	}
	return res
}

func alignFlatI64(ctx alignSegmentContext, src []int64, tail, outLen int) []int64 {
	res := make([]int64, outLen*tail)
	n := ctx.n
	slopeLeft := make([]float64, tail)
	slopeRight := make([]float64, tail)
	if n > 0 {
		if ctx.dxLeft != 0 {
			for c := 0; c < tail; c++ {
				slopeLeft[c] = float64(src[tail+c]-src[c]) / ctx.dxLeft
			}
		}
		if ctx.dxRight != 0 {
			base := (n - 1) * tail
			for c := 0; c < tail; c++ {
				slopeRight[c] = float64(src[tail+base+c]-src[base+c]) / ctx.dxRight
			}
		}
	}
	for i, p := range ctx.plan {
		rowOff := i * tail
		switch {
		case p.extrapLeft:
			dx := p.v - ctx.tLeft
			for c := 0; c < tail; c++ {
				res[rowOff+c] = int64(math.Round(float64(src[c]) + slopeLeft[c]*dx))
			}
		case p.extrapRight:
			base := n * tail
			dx := p.v - ctx.tRight
			for c := 0; c < tail; c++ {
				res[rowOff+c] = int64(math.Round(float64(src[base+c]) + slopeRight[c]*dx))
			}
		default:
			off0 := p.i0 * tail
			off1 := (p.i0 + 1) * tail
			inv := 1 - p.frac
			for c := 0; c < tail; c++ {
				v := float64(src[off0+c])*inv + float64(src[off1+c])*p.frac
				res[rowOff+c] = int64(math.Round(v))
			}
		}
	}
	return res
}

func align1DWithContext(ctx alignSegmentContext, arr npzArray) any {
	out := arr.newFlat(len(ctx.plan))
	n := ctx.n
	var slopeLeft, slopeRight float64
	if n > 0 && ctx.dxLeft != 0 {
		slopeLeft = (arr.valueAt(1) - arr.valueAt(0)) / ctx.dxLeft
	}
	if n > 0 && ctx.dxRight != 0 {
		slopeRight = (arr.valueAt(n) - arr.valueAt(n-1)) / ctx.dxRight
	}
	for i, p := range ctx.plan {
		var v float64
		switch {
		case p.extrapLeft:
			v = arr.valueAt(0) + slopeLeft*(p.v-ctx.tLeft)
		case p.extrapRight:
			v = arr.valueAt(n) + slopeRight*(p.v-ctx.tRight)
		default:
			v = arr.valueAt(p.i0)*(1-p.frac) + arr.valueAt(p.i0+1)*p.frac
		}
		arr.setFromFloat64(out, i, v)
	}
	return out
}

func alignArray(tsCrop []float64, arr npzArray, targetTs []float64) (any, error) {
	ctx := newAlignSegmentContext(alignTimeWindow{tsCrop: tsCrop}, targetTs)
	return alignArrayWithContext(ctx, arr)
}

func flatToNPZValue(arr npzArray) (any, error) {
	shape := arr.shape
	switch arr.dtype {
	case npzFloat32:
		return nestFlat(arr.data.([]float32), shape)
	case npzFloat64:
		return nestFlat(arr.data.([]float64), shape)
	case npzInt64:
		return nestFlat(arr.data.([]int64), shape)
	default:
		return nil, fmt.Errorf("unsupported dtype")
	}
}

func nestFlat[T float32 | float64 | int64](flat []T, shape []int) (any, error) {
	switch len(shape) {
	case 1:
		out := make([]T, shape[0])
		copy(out, flat)
		return out, nil
	case 2:
		Tn, D := shape[0], shape[1]
		out := make([][]T, Tn)
		for i := 0; i < Tn; i++ {
			out[i] = flat[i*D : (i+1)*D]
		}
		return out, nil
	case 3:
		Tn, D1, D2 := shape[0], shape[1], shape[2]
		out := make([][][]T, Tn)
		slice := D1 * D2
		for i := 0; i < Tn; i++ {
			out[i] = make([][]T, D1)
			for j := 0; j < D1; j++ {
				out[i][j] = flat[i*slice+j*D2 : i*slice+(j+1)*D2]
			}
		}
		return out, nil
	default:
		v, _, err := buildNested(flat, shape, 0)
		return v, err
	}
}

func buildNested[T float32 | float64 | int64](flat []T, shape []int, offset int) (any, int, error) {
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
		v, next, err := buildNested(flat, rest, pos)
		if err != nil {
			return nil, 0, err
		}
		out[i] = v
		pos = next
	}
	return out, pos, nil
}
