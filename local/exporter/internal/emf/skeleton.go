package emf

import (
	"fmt"

	"codeberg.org/sbinet/npyio/npz"
)

const numSkeletonNodes = 25

// InvalidEvent marks a time range where EMF pose is invalid (Unix milliseconds).
type InvalidEvent struct {
	Start  float64 // inclusive, ms
	End    float64 // exclusive upper for coverage until Resume if set
	Resume float64 // if > 0, invalid until Resume; else until End
	Reason string
}

// CoversSec reports whether absolute Unix seconds fall in this invalid window.
// Interval is [start, resume) when Resume>0, else [start, end).
func (e InvalidEvent) CoversSec(tsSec float64) bool {
	startSec := e.Start / 1000.0
	endSec := e.End / 1000.0
	if e.Resume > 0 {
		endSec = e.Resume / 1000.0
	}
	return tsSec >= startSec && tsSec < endSec
}

// Skeleton holds one-hand EMF skeleton timeseries (host clock, mm / xyzw, wrist_local).
type Skeleton struct {
	TimestampsSec []float64 // emf_received_timestamp_sec
	PositionsMM   []float64 // flat [N*25*3]
	QuatsXYZW     []float64 // flat [N*25*4]
	MetadataJSON  string
	N             int
}

// LoadSkeleton loads an emf_skeleton_*.npz file.
func LoadSkeleton(path string) (*Skeleton, error) {
	r, err := npz.Open(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()

	ts, err := readFloat64Series(r, "emf_received_timestamp_sec")
	if err != nil {
		return nil, err
	}
	pos, shape, err := readFloat64Array(r, "positions_local_mm")
	if err != nil {
		return nil, err
	}
	if len(shape) != 3 || shape[0] != len(ts) || shape[1] != numSkeletonNodes || shape[2] != 3 {
		return nil, fmt.Errorf("%s positions_local_mm shape %v want [%d,25,3]", path, shape, len(ts))
	}
	quat, qshape, err := readFloat64Array(r, "orientations_local_xyzw")
	if err != nil {
		return nil, err
	}
	if len(qshape) != 3 || qshape[0] != len(ts) || qshape[1] != numSkeletonNodes || qshape[2] != 4 {
		return nil, fmt.Errorf("%s orientations_local_xyzw shape %v want [%d,25,4]", path, qshape, len(ts))
	}
	meta, _ := readStringScalar(r, "metadata_json")
	return &Skeleton{
		TimestampsSec: ts,
		PositionsMM:   pos,
		QuatsXYZW:     quat,
		MetadataJSON:  meta,
		N:             len(ts),
	}, nil
}

// WindowCrop returns samples in [startSec, endSec]. If empty, keeps nearest to startSec.
func (s *Skeleton) WindowCrop(startSec, endSec float64) *Skeleton {
	if s == nil || s.N == 0 {
		return &Skeleton{}
	}
	idxs := make([]int, 0, s.N)
	for i, t := range s.TimestampsSec {
		if t >= startSec && t <= endSec {
			idxs = append(idxs, i)
		}
	}
	if len(idxs) == 0 {
		idxs = []int{nearestIndex(s.TimestampsSec, startSec)}
	}
	return s.selectRows(idxs)
}

func (s *Skeleton) selectRows(idxs []int) *Skeleton {
	n := len(idxs)
	out := &Skeleton{
		TimestampsSec: make([]float64, n),
		PositionsMM:   make([]float64, n*numSkeletonNodes*3),
		QuatsXYZW:     make([]float64, n*numSkeletonNodes*4),
		MetadataJSON:  s.MetadataJSON,
		N:             n,
	}
	for oi, i := range idxs {
		out.TimestampsSec[oi] = s.TimestampsSec[i]
		copy(out.PositionsMM[oi*numSkeletonNodes*3:(oi+1)*numSkeletonNodes*3],
			s.PositionsMM[i*numSkeletonNodes*3:(i+1)*numSkeletonNodes*3])
		copy(out.QuatsXYZW[oi*numSkeletonNodes*4:(oi+1)*numSkeletonNodes*4],
			s.QuatsXYZW[i*numSkeletonNodes*4:(i+1)*numSkeletonNodes*4])
	}
	return out
}

// WriteRawNPZ writes original keys/units (mm).
func (s *Skeleton) WriteRawNPZ(path string) error {
	return npz.Write(path, map[string]any{
		"emf_received_timestamp_sec": s.TimestampsSec,
		"positions_local_mm":         reshape3(s.PositionsMM, s.N, numSkeletonNodes, 3),
		"orientations_local_xyzw":    reshape3(s.QuatsXYZW, s.N, numSkeletonNodes, 4),
		"metadata_json":              s.MetadataJSON,
	})
}

// AlignedSkeleton is resampled to target timestamps; positions in meters.
type AlignedSkeleton struct {
	TimestampsSec []float64
	PositionsM    []float64 // flat [T*25*3]
	QuatsXYZW     []float64 // flat [T*25*4]
	Valid         []bool    // flat [T] — false inside invalid_events
	MetadataJSON  string
	T             int
}

// AlignToTimestamps interpolates pose and applies invalid_events mask.
func (s *Skeleton) AlignToTimestamps(targetTs []float64, invalid []InvalidEvent) *AlignedSkeleton {
	tCount := len(targetTs)
	out := &AlignedSkeleton{
		TimestampsSec: append([]float64(nil), targetTs...),
		PositionsM:    make([]float64, tCount*numSkeletonNodes*3),
		QuatsXYZW:     make([]float64, tCount*numSkeletonNodes*4),
		Valid:         make([]bool, tCount),
		MetadataJSON:  s.MetadataJSON,
		T:             tCount,
	}
	for i := range out.Valid {
		out.Valid[i] = true
	}
	if s == nil || s.N == 0 || tCount == 0 {
		return out
	}
	plan := buildInterpPlan(s.TimestampsSec, targetTs)
	for node := 0; node < numSkeletonNodes; node++ {
		posX := make([]float64, s.N)
		posY := make([]float64, s.N)
		posZ := make([]float64, s.N)
		qs := make([][4]float64, s.N)
		for i := 0; i < s.N; i++ {
			base := i*numSkeletonNodes*3 + node*3
			posX[i] = s.PositionsMM[base]
			posY[i] = s.PositionsMM[base+1]
			posZ[i] = s.PositionsMM[base+2]
			qbase := i*numSkeletonNodes*4 + node*4
			qs[i] = [4]float64{
				s.QuatsXYZW[qbase], s.QuatsXYZW[qbase+1],
				s.QuatsXYZW[qbase+2], s.QuatsXYZW[qbase+3],
			}
		}
		for ti, p := range plan {
			v := targetTs[ti]
			out.PositionsM[ti*numSkeletonNodes*3+node*3] = pickScalar(p, s.TimestampsSec, posX, v) / 1000.0
			out.PositionsM[ti*numSkeletonNodes*3+node*3+1] = pickScalar(p, s.TimestampsSec, posY, v) / 1000.0
			out.PositionsM[ti*numSkeletonNodes*3+node*3+2] = pickScalar(p, s.TimestampsSec, posZ, v) / 1000.0
			q := pickQuat(p, s.TimestampsSec, qs)
			out.QuatsXYZW[ti*numSkeletonNodes*4+node*4] = q[0]
			out.QuatsXYZW[ti*numSkeletonNodes*4+node*4+1] = q[1]
			out.QuatsXYZW[ti*numSkeletonNodes*4+node*4+2] = q[2]
			out.QuatsXYZW[ti*numSkeletonNodes*4+node*4+3] = q[3]
		}
	}
	for ti, ts := range targetTs {
		for _, ev := range invalid {
			if ev.CoversSec(ts) {
				out.Valid[ti] = false
				break
			}
		}
	}
	return out
}

// WriteAlignedNPZ writes meter positions and xyzw orientations.
func (a *AlignedSkeleton) WriteAlignedNPZ(path string) error {
	return npz.Write(path, map[string]any{
		"timestamps":              a.TimestampsSec,
		"positions_m":             reshape3(a.PositionsM, a.T, numSkeletonNodes, 3),
		"orientations_local_xyzw": reshape3(a.QuatsXYZW, a.T, numSkeletonNodes, 4),
		"valid":                   a.Valid,
		"metadata_json":           a.MetadataJSON,
	})
}
