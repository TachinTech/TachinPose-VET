package lerobot

import (
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// VideoFrameIndices maps the retained stereo time axis back to MP4 frame indices.
// A decoded/pairing gap must not shift the remainder of an exported video.
func (w WorldPoseBundle) VideoFrameIndices(inputDir string, eye int, frames []int, videoFrames int) ([]int, error) {
	out := append([]int(nil), frames...)
	if !w.wp.soma15 {
		return out, nil
	}
	name := "video_left_ts.csv"
	if eye == 1 {
		name = "video_right_ts.csv"
	}
	f, err := os.Open(filepath.Join(inputDir, name))
	if os.IsNotExist(err) {
		if videoFrames == w.FrameCount() {
			return out, nil
		}
		return nil, fmt.Errorf("%s required to map %d pose frames to %d video frames", name, w.FrameCount(), videoFrames)
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, err
	}
	if len(rows) < 2 {
		return nil, fmt.Errorf("empty %s", name)
	}
	cols := map[string]int{}
	for i, h := range rows[0] {
		cols[strings.TrimSpace(h)] = i
	}
	tc, ok := cols["hw_timestamp_s"]
	if !ok {
		return nil, fmt.Errorf("%s missing hw_timestamp_s", name)
	}
	fc, ok := cols["file_seq"]
	if !ok {
		return nil, fmt.Errorf("%s missing file_seq", name)
	}
	stamps := make([]int64, 0, len(rows)-1)
	indices := make([]int, 0, len(rows)-1)
	for _, row := range rows[1:] {
		if tc >= len(row) || fc >= len(row) {
			return nil, fmt.Errorf("malformed %s", name)
		}
		ts, err := strconv.ParseFloat(row[tc], 64)
		if err != nil || math.IsNaN(ts) || math.IsInf(ts, 0) {
			return nil, fmt.Errorf("invalid timestamp in %s", name)
		}
		seq, err := strconv.Atoi(row[fc])
		if err != nil || seq < 1 {
			return nil, fmt.Errorf("invalid file_seq in %s", name)
		}
		stamps = append(stamps, int64(math.Round(ts*1e9)))
		indices = append(indices, seq-1)
	}
	if !sort.SliceIsSorted(stamps, func(i, j int) bool { return stamps[i] < stamps[j] }) {
		return nil, fmt.Errorf("unordered %s", name)
	}
	prev := -1
	for i, frame := range frames {
		target := w.wp.timestampNS[frame]
		j := sort.Search(len(stamps), func(j int) bool { return stamps[j] >= target })
		best := -1
		distance := int64(math.MaxInt64)
		for _, candidate := range []int{j - 1, j} {
			if candidate >= 0 && candidate < len(stamps) && indices[candidate] > prev {
				d := stamps[candidate] - target
				if d < 0 {
					d = -d
				}
				if d < distance {
					best = candidate
					distance = d
				}
			}
		}
		limit := int64(1024)
		if eye == 1 {
			limit = 2000000
		}
		if best < 0 || distance > limit || indices[best] >= videoFrames {
			return nil, fmt.Errorf("no matching %s video frame for timestamp_ns=%d", name, target)
		}
		out[i] = indices[best]
		prev = out[i]
	}
	return out, nil
}

func (wp worldPoseData) reconcileFrames(left, right, video int) (int, error) {
	if !wp.soma15 {
		return reconcileFrameCounts(wp.joints.shape[1], left, right, video)
	}
	n := wp.joints.shape[1]
	if left != n || right != n {
		return 0, fmt.Errorf("1.5 requires all %d pose frames: tactile_left=%d tactile_right=%d", n, left, right)
	}
	return n, nil
}

// VideoSelectionFilter supports gaps as well as contiguous selections.
func VideoSelectionFilter(indices []int, fps int) string {
	parts := []string{}
	for i := 0; i < len(indices); {
		start, end := indices[i], indices[i]
		i++
		for i < len(indices) && indices[i] == end+1 {
			end = indices[i]
			i++
		}
		parts = append(parts, fmt.Sprintf("between(n\\,%d\\,%d)", start, end))
	}
	return fmt.Sprintf("select='%s',setpts=N/(%d*TB)", strings.Join(parts, "+"), fps)
}
