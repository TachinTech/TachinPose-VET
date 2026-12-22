package emf

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// SegmentAlignInput drives per-segment EMF alignment (raw sidecar is prepared pre-inference).
type SegmentAlignInput struct {
	FingertipsLeft  *Fingertips
	FingertipsRight *Fingertips
	SkeletonLeft    *Skeleton
	SkeletonRight   *Skeleton
	InvalidLeft     []InvalidEvent
	InvalidRight    []InvalidEvent
	TargetTs        []float64
	Write           func(localPath, objectKey string) error
	OutputPrefix    string
	MetaPath        string // local meta_data.json for layout; optional
}

// AlignSegment writes aligned npz for both hands (and emf_layout.json) in the episode directory.
// Raw high-rate crops are expected from pre-inference prep; this step does not rewrite them.
func AlignSegment(in SegmentAlignInput) error {
	if len(in.TargetTs) == 0 {
		return fmt.Errorf("empty target timestamps")
	}
	start, end := in.TargetTs[0], in.TargetTs[len(in.TargetTs)-1]

	type job struct {
		name string
		fn   func(tmp string) error
		key  string
	}
	jobs := []job{}

	addFT := func(side string, src *Fingertips) {
		if src == nil {
			return
		}
		raw := src.WindowCrop(start, end)
		aligned := raw.AlignToTimestamps(in.TargetTs)
		jobs = append(jobs,
			job{
				name: "emf_fingertips_" + side + "_aligned",
				key:  in.OutputPrefix + "/emf_fingertips_" + side + "_aligned.npz",
				fn:   func(tmp string) error { return aligned.WriteAlignedNPZ(tmp) },
			},
		)
	}
	addSk := func(side string, src *Skeleton, invalid []InvalidEvent) {
		if src == nil {
			return
		}
		raw := src.WindowCrop(start, end)
		aligned := raw.AlignToTimestamps(in.TargetTs, invalid)
		jobs = append(jobs,
			job{
				name: "emf_skeleton_" + side + "_aligned",
				key:  in.OutputPrefix + "/emf_skeleton_" + side + "_aligned.npz",
				fn:   func(tmp string) error { return aligned.WriteAlignedNPZ(tmp) },
			},
		)
	}
	addFT("left", in.FingertipsLeft)
	addFT("right", in.FingertipsRight)
	addSk("left", in.SkeletonLeft, in.InvalidLeft)
	addSk("right", in.SkeletonRight, in.InvalidRight)

	ts := time.Now().UnixNano()
	for i, j := range jobs {
		tmp := filepath.Join(os.TempDir(), fmt.Sprintf("tachin-%s-%d.npz", j.name, ts+int64(i)))
		if err := j.fn(tmp); err != nil {
			_ = os.Remove(tmp)
			return fmt.Errorf("%s: %w", j.name, err)
		}
		if err := in.Write(tmp, j.key); err != nil {
			_ = os.Remove(tmp)
			return fmt.Errorf("write %s: %w", j.key, err)
		}
		_ = os.Remove(tmp)
	}

	if in.MetaPath != "" {
		layout, err := BuildLayoutJSON(in.MetaPath, in.FingertipsLeft, in.FingertipsRight, in.SkeletonLeft, in.SkeletonRight)
		if err != nil && layout == nil {
			return err
		}
		tmp := filepath.Join(os.TempDir(), fmt.Sprintf("tachin-emf-layout-%d.json", ts))
		b, mErr := json.MarshalIndent(layout, "", "  ")
		if mErr != nil {
			return mErr
		}
		if err := os.WriteFile(tmp, b, 0o644); err != nil {
			return err
		}
		if err := in.Write(tmp, in.OutputPrefix+"/emf_layout.json"); err != nil {
			_ = os.Remove(tmp)
			return err
		}
		_ = os.Remove(tmp)
	}
	return nil
}
