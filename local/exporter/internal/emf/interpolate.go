package emf

import "math"

type interpPoint struct {
	extrapLeft  bool
	extrapRight bool
	i0          int
	frac        float64
}

// buildInterpPlan maps each target time onto sorted source times.
func buildInterpPlan(x, xnew []float64) []interpPoint {
	plan := make([]interpPoint, len(xnew))
	if len(x) == 0 {
		for i := range xnew {
			plan[i] = interpPoint{extrapLeft: true}
		}
		return plan
	}
	n := len(x) - 1
	j := 0
	for i, v := range xnew {
		switch {
		case v < x[0]:
			plan[i] = interpPoint{extrapLeft: true}
		case v > x[n]:
			plan[i] = interpPoint{extrapRight: true}
		default:
			for j < n && x[j+1] < v {
				j++
			}
			denom := x[j+1] - x[j]
			frac := 0.0
			if denom != 0 {
				frac = (v - x[j]) / denom
			}
			plan[i] = interpPoint{i0: j, frac: frac}
		}
	}
	return plan
}

func nearestIndex(x []float64, v float64) int {
	if len(x) == 0 {
		return 0
	}
	best := 0
	bestD := math.Abs(x[0] - v)
	for i := 1; i < len(x); i++ {
		d := math.Abs(x[i] - v)
		if d < bestD {
			bestD = d
			best = i
		}
	}
	return best
}

func lerpScalar(a, b, frac float64) float64 {
	return a + (b-a)*frac
}

// linearExtrapolate uses end slopes like tactile alignFlatF64.
func linearExtrapolate(x []float64, y []float64, v float64, left bool) float64 {
	n := len(x)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return y[0]
	}
	if left {
		dx := x[1] - x[0]
		if dx == 0 {
			return y[0]
		}
		slope := (y[1] - y[0]) / dx
		return y[0] + slope*(v-x[0])
	}
	dx := x[n-1] - x[n-2]
	if dx == 0 {
		return y[n-1]
	}
	slope := (y[n-1] - y[n-2]) / dx
	return y[n-1] + slope*(v-x[n-1])
}

func normalizeQuat(q [4]float64) [4]float64 {
	n := math.Sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])
	if n < 1e-12 {
		return [4]float64{0, 0, 0, 1}
	}
	return [4]float64{q[0] / n, q[1] / n, q[2] / n, q[3] / n}
}

// slerpXYZW interpolates unit quaternions with shortest-path slerp.
// Outside the source range, holds the endpoint quaternion (no linear extrap).
func slerpXYZW(qa, qb [4]float64, frac float64) [4]float64 {
	qa = normalizeQuat(qa)
	qb = normalizeQuat(qb)
	dot := qa[0]*qb[0] + qa[1]*qb[1] + qa[2]*qb[2] + qa[3]*qb[3]
	if dot < 0 {
		qb = [4]float64{-qb[0], -qb[1], -qb[2], -qb[3]}
		dot = -dot
	}
	if dot > 0.9995 {
		return normalizeQuat([4]float64{
			lerpScalar(qa[0], qb[0], frac),
			lerpScalar(qa[1], qb[1], frac),
			lerpScalar(qa[2], qb[2], frac),
			lerpScalar(qa[3], qb[3], frac),
		})
	}
	theta0 := math.Acos(math.Min(1, math.Max(-1, dot)))
	theta := theta0 * frac
	sinTheta0 := math.Sin(theta0)
	s0 := math.Cos(theta) - dot*math.Sin(theta)/sinTheta0
	s1 := math.Sin(theta) / sinTheta0
	return normalizeQuat([4]float64{
		s0*qa[0] + s1*qb[0],
		s0*qa[1] + s1*qb[1],
		s0*qa[2] + s1*qb[2],
		s0*qa[3] + s1*qb[3],
	})
}

func pickQuat(plan interpPoint, x []float64, qs [][4]float64) [4]float64 {
	n := len(qs)
	if n == 0 {
		return [4]float64{0, 0, 0, 1}
	}
	if plan.extrapLeft || n == 1 {
		return qs[0]
	}
	if plan.extrapRight {
		return qs[n-1]
	}
	i1 := plan.i0 + 1
	if i1 >= n {
		return qs[plan.i0]
	}
	return slerpXYZW(qs[plan.i0], qs[i1], plan.frac)
}

func pickScalar(plan interpPoint, x, y []float64, v float64) float64 {
	n := len(y)
	if n == 0 {
		return 0
	}
	if plan.extrapLeft {
		return linearExtrapolate(x, y, v, true)
	}
	if plan.extrapRight {
		return linearExtrapolate(x, y, v, false)
	}
	i1 := plan.i0 + 1
	if i1 >= n {
		return y[plan.i0]
	}
	return lerpScalar(y[plan.i0], y[i1], plan.frac)
}
