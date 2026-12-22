package tactile

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"codeberg.org/sbinet/npyio/npz"
)

const npzCacheMaxBytes = 200 * 1024 * 1024

// NPZSource is a file-backed tactile NPZ handle. Timestamps and array entry
// names are always kept in memory. When the source file is <= npzCacheMaxBytes,
// all sensor arrays are loaded once and reused across segment alignments;
// larger files stream one array at a time per align.
//
// The source file at path must remain on disk until all AlignToFile /
// AlignToTimestamps calls on this handle finish; NPZSource does not copy or own the file.
type NPZSource struct {
	path         string
	timestamps   []float64
	arrayEntries []string
	cached       map[string]npzArray // non-nil when full-file cache is active
}

// OpenNPZSource opens a decrypted tactile NPZ for repeated segment alignment.
func OpenNPZSource(path string) (*NPZSource, error) {
	ts, entries, err := loadNPZMetadata(path)
	if err != nil {
		return nil, err
	}
	s := &NPZSource{path: path, timestamps: ts, arrayEntries: entries}
	if err := s.tryLoadCache(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *NPZSource) tryLoadCache() error {
	fi, err := os.Stat(s.path)
	if err != nil || fi.Size() > npzCacheMaxBytes {
		return nil
	}
	r, err := npz.Open(s.path)
	if err != nil {
		return err
	}
	defer r.Close()

	cached := make(map[string]npzArray, len(s.arrayEntries))
	for _, entry := range s.arrayEntries {
		base := strings.TrimSuffix(entry, ".npy")
		if !shouldAlignTactileArray(base) {
			continue
		}
		arr, err := readNPZArray(r, entry)
		if err != nil {
			return err
		}
		if len(arr.shape) == 0 || arr.shape[0] != len(s.timestamps) {
			return fmt.Errorf("%s array %s shape mismatch", s.path, base)
		}
		cached[base] = arr
	}
	s.cached = cached
	return nil
}

// AlignToFile aligns one segment/window directly to an output NPZ.
func (s *NPZSource) AlignToFile(targetTs []float64, outPath string) error {
	return alignNPZSourceToFile(s, targetTs, outPath)
}

// AlignToTimestamps aligns to an in-memory map (temp file + reload). Prefer AlignToFile in hot paths.
func (s *NPZSource) AlignToTimestamps(targetTs []float64) (map[string]any, error) {
	return alignToMapViaTemp(s, targetTs)
}

func alignToMapViaTemp(s *NPZSource, targetTs []float64) (map[string]any, error) {
	f, err := os.CreateTemp(filepath.Dir(s.path), "tachin-aligned-*.npz")
	if err != nil {
		return nil, err
	}
	tmp := f.Name()
	_ = f.Close()
	defer os.Remove(tmp)

	if err := s.AlignToFile(targetTs, tmp); err != nil {
		return nil, err
	}
	return loadNPZAsMap(tmp)
}

func loadNPZAsMap(path string) (map[string]any, error) {
	r, err := npz.Open(path)
	if err != nil {
		return nil, err
	}
	defer r.Close()

	out := make(map[string]any, len(r.Keys()))
	for _, entry := range r.Keys() {
		base := strings.TrimSuffix(entry, ".npy")
		if base == "timestamps" {
			ts, err := readNPZTimestamps(r, entry)
			if err != nil {
				return nil, err
			}
			out[base] = ts
			continue
		}
		if shouldAlignTactileArray(base) {
			arr, err := readNPZArray(r, entry)
			if err != nil {
				return nil, err
			}
			val, err := flatToNPZValue(arr)
			if err != nil {
				return nil, err
			}
			out[base] = val
			continue
		}
		val, err := readNPZWriteValuePreserve(r, entry)
		if err != nil {
			return nil, err
		}
		out[base] = val
	}
	return out, nil
}

func loadNPZMetadata(path string) ([]float64, []string, error) {
	r, err := npz.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer r.Close()

	tsName := npzEntryName(r.Keys(), "timestamps")
	if tsName == "" {
		return nil, nil, fmt.Errorf("%s missing timestamps", path)
	}
	timestamps, err := readNPZTimestamps(r, tsName)
	if err != nil {
		return nil, nil, err
	}

	var entries []string
	for _, entry := range r.Keys() {
		base := strings.TrimSuffix(entry, ".npy")
		if base == "timestamps" {
			continue
		}
		entries = append(entries, entry)
	}
	sort.Strings(entries)
	return timestamps, entries, nil
}

type alignTimeWindow struct {
	mask   []bool
	tsCrop []float64
}

func computeAlignTimeWindow(npzPath string, tsTac []float64, targetTs []float64) (alignTimeWindow, error) {
	if len(targetTs) == 0 {
		return alignTimeWindow{}, fmt.Errorf("empty target timeline")
	}
	tStart := targetTs[0]
	tEnd := targetTs[len(targetTs)-1]

	mask := make([]bool, len(tsTac))
	anyMask := false
	for i, t := range tsTac {
		mask[i] = t >= tStart-0.1 && t <= tEnd+0.1
		if mask[i] {
			anyMask = true
		}
	}
	if !anyMask {
		tsMin, tsMax := float64(0), float64(0)
		if len(tsTac) > 0 {
			tsMin, tsMax = tsTac[0], tsTac[0]
			for _, t := range tsTac[1:] {
				if t < tsMin {
					tsMin = t
				}
				if t > tsMax {
					tsMax = t
				}
			}
		}
		return alignTimeWindow{}, fmt.Errorf(
			"Tactile and video time ranges do not overlap: file=%s, target=[%.6f, %.6f], tactile=[%.6f, %.6f]",
			filepath.Base(npzPath), tStart, tEnd, tsMin, tsMax,
		)
	}

	tsCrop := make([]float64, 0, len(tsTac))
	for i, m := range mask {
		if m {
			tsCrop = append(tsCrop, tsTac[i])
		}
	}
	return alignTimeWindow{mask: mask, tsCrop: tsCrop}, nil
}

func alignNPZSourceToFile(s *NPZSource, targetTs []float64, outPath string) error {
	ctx, err := buildAlignSegmentContext(s.path, s.timestamps, targetTs)
	if err != nil {
		return err
	}

	w, err := npz.Create(outPath)
	if err != nil {
		return err
	}
	if err := w.Write("timestamps", targetTs); err != nil {
		_ = w.Close()
		return err
	}

	needsReader := s.cached == nil
	if !needsReader {
		for _, entry := range s.arrayEntries {
			base := strings.TrimSuffix(entry, ".npy")
			if !isADMatrix(base) && !shouldAlignTactileArray(base) {
				needsReader = true
				break
			}
		}
	}
	var r *npz.Reader
	if needsReader {
		r, err = npz.Open(s.path)
		if err != nil {
			_ = w.Close()
			return err
		}
		defer r.Close()
	}

	for _, entry := range s.arrayEntries {
		base := strings.TrimSuffix(entry, ".npy")
		// AD samples belong to the original-rate sidecar, not the pose timeline.
		if isADMatrix(base) {
			continue
		}
		if !shouldAlignTactileArray(base) {
			if r == nil {
				_ = w.Close()
				return fmt.Errorf("reader unavailable for passthrough array %s", base)
			}
			val, err := readNPZWriteValuePreserve(r, entry)
			if err != nil {
				_ = w.Close()
				return err
			}
			if err := w.Write(base, val); err != nil {
				_ = w.Close()
				return err
			}
			continue
		}

		var arr npzArray
		if s.cached != nil {
			var ok bool
			arr, ok = s.cached[base]
			if !ok {
				_ = w.Close()
				return fmt.Errorf("missing cached tactile array: %s", base)
			}
		} else {
			arr, err = readNPZArray(r, entry)
			if err != nil {
				_ = w.Close()
				return err
			}
		}
		if err != nil {
			_ = w.Close()
			return err
		}
		if len(arr.shape) == 0 || arr.shape[0] != len(s.timestamps) {
			_ = w.Close()
			return fmt.Errorf("%s array %s shape mismatch", s.path, base)
		}
		cropped := applyTimeMask(arr, ctx.win.mask)
		val, err := alignArrayWithContext(ctx, cropped)
		if err != nil {
			_ = w.Close()
			return fmt.Errorf("%s: %w", base, err)
		}
		if err := w.Write(base, val); err != nil {
			_ = w.Close()
			return err
		}
	}
	return w.Close()
}

// alignNPZFileToFile aligns using a path without NPZSource (opens metadata + streams each call).
func alignNPZFileToFile(npzPath string, tsTac []float64, arrayEntries []string, targetTs []float64, outPath string) error {
	s := &NPZSource{path: npzPath, timestamps: tsTac, arrayEntries: arrayEntries}
	return alignNPZSourceToFile(s, targetTs, outPath)
}

func alignLoadedToTimestamps(npzPath string, tsTac []float64, arrays map[string]npzArray, targetTs []float64) (map[string]any, error) {
	ctx, err := buildAlignSegmentContext(npzPath, tsTac, targetTs)
	if err != nil {
		return nil, err
	}

	aligned := make(map[string]any)
	for key, arr := range arrays {
		cropped := applyTimeMask(arr, ctx.win.mask)
		val, err := alignArrayWithContext(ctx, cropped)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", key, err)
		}
		aligned[key] = val
	}
	aligned["timestamps"] = targetTs
	return aligned, nil
}
func isADMatrix(key string) bool {
	return key == "raw_ad" || key == "zero_samples_ad"
}
