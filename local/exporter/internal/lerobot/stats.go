package lerobot

import (
	"bytes"
	"fmt"
	"math"
	"os/exec"
	"strings"
)

const (
	defaultDataFileSizeInMB  = 100
	defaultVideoFileSizeInMB = 200
	defaultQuantileBins      = 5000
)

var defaultQuantiles = []float64{0.01, 0.10, 0.50, 0.90, 0.99}

type FeatureStats struct {
	Min   any
	Max   any
	Mean  any
	Std   any
	Count []int64
	Q01   any
	Q10   any
	Q50   any
	Q90   any
	Q99   any
}

type runningQuantileStats struct {
	count           int
	mean            []float64
	meanOfSquares   []float64
	min             []float64
	max             []float64
	histograms      [][]float64
	binEdges        [][]float64
	quantileList    []float64
	numQuantileBins int
}

func newRunningQuantileStats(dim int) *runningQuantileStats {
	return &runningQuantileStats{
		quantileList:    defaultQuantiles,
		numQuantileBins: defaultQuantileBins,
		mean:            make([]float64, dim),
		meanOfSquares:   make([]float64, dim),
		min:             make([]float64, dim),
		max:             make([]float64, dim),
		histograms:      make([][]float64, dim),
		binEdges:        make([][]float64, dim),
	}
}

func (r *runningQuantileStats) update(batch [][]float64) {
	if len(batch) == 0 {
		return
	}
	dim := len(batch[0])
	if r.count == 0 {
		r.mean = make([]float64, dim)
		r.meanOfSquares = make([]float64, dim)
		r.min = make([]float64, dim)
		r.max = make([]float64, dim)
		r.histograms = make([][]float64, dim)
		r.binEdges = make([][]float64, dim)
		for j := 0; j < dim; j++ {
			r.min[j] = batch[0][j]
			r.max[j] = batch[0][j]
		}
		for _, row := range batch {
			for j := 0; j < dim; j++ {
				if row[j] < r.min[j] {
					r.min[j] = row[j]
				}
				if row[j] > r.max[j] {
					r.max[j] = row[j]
				}
			}
		}
		for j := 0; j < dim; j++ {
			r.histograms[j] = make([]float64, r.numQuantileBins)
			r.binEdges[j] = linspace(r.min[j]-1e-10, r.max[j]+1e-10, r.numQuantileBins+1)
		}
		r.count = len(batch)
		r.mean = columnMean(batch, dim)
		r.meanOfSquares = columnMeanSquares(batch, dim)
		r.updateHistograms(batch)
		return
	}

	numElements := len(batch)
	newMax := append([]float64(nil), r.max...)
	newMin := append([]float64(nil), r.min...)
	maxChanged := false
	minChanged := false
	for _, row := range batch {
		for j := 0; j < dim; j++ {
			if row[j] > newMax[j] {
				newMax[j] = row[j]
				maxChanged = true
			}
			if row[j] < newMin[j] {
				newMin[j] = row[j]
				minChanged = true
			}
		}
	}
	r.max = newMax
	r.min = newMin
	if maxChanged || minChanged {
		r.adjustHistograms()
	}

	r.count += numElements
	batchMean := columnMean(batch, dim)
	batchMeanSquares := columnMeanSquares(batch, dim)
	for j := 0; j < dim; j++ {
		r.mean[j] += (batchMean[j] - r.mean[j]) * (float64(numElements) / float64(r.count))
		r.meanOfSquares[j] += (batchMeanSquares[j] - r.meanOfSquares[j]) * (float64(numElements) / float64(r.count))
	}
	r.updateHistograms(batch)
}

func (r *runningQuantileStats) statistics(count int64) (map[string][]float64, error) {
	if r.count < 2 {
		return nil, fmt.Errorf("cannot compute statistics for less than 2 vectors")
	}
	dim := len(r.mean)
	stats := map[string][]float64{
		"min":  append([]float64(nil), r.min...),
		"max":  append([]float64(nil), r.max...),
		"mean": append([]float64(nil), r.mean...),
		"std":  make([]float64, dim),
	}
	for j := 0; j < dim; j++ {
		variance := r.meanOfSquares[j] - r.mean[j]*r.mean[j]
		if variance < 0 {
			variance = 0
		}
		stats["std"][j] = math.Sqrt(variance)
	}
	quantiles := r.computeQuantiles()
	for i, q := range r.quantileList {
		key := fmt.Sprintf("q%02d", int(q*100))
		stats[key] = quantiles[i]
	}
	stats["count"] = []float64{float64(count)}
	return stats, nil
}

func (r *runningQuantileStats) adjustHistograms() {
	for i := range r.histograms {
		oldEdges := r.binEdges[i]
		oldHist := r.histograms[i]
		padding := (r.max[i] - r.min[i]) * 1e-10
		newEdges := linspace(r.min[i]-padding, r.max[i]+padding, r.numQuantileBins+1)
		newHist := make([]float64, r.numQuantileBins)
		for binIdx := 0; binIdx < len(oldHist); binIdx++ {
			count := oldHist[binIdx]
			if count <= 0 {
				continue
			}
			oldCenter := (oldEdges[binIdx] + oldEdges[binIdx+1]) / 2
			idx := searchSorted(newEdges, oldCenter) - 1
			if idx < 0 {
				idx = 0
			}
			if idx >= r.numQuantileBins {
				idx = r.numQuantileBins - 1
			}
			newHist[idx] += count
		}
		r.histograms[i] = newHist
		r.binEdges[i] = newEdges
	}
}

func (r *runningQuantileStats) updateHistograms(batch [][]float64) {
	for j := 0; j < len(r.histograms); j++ {
		edges := r.binEdges[j]
		for _, row := range batch {
			val := row[j]
			idx := searchSorted(edges, val) - 1
			if idx < 0 {
				idx = 0
			}
			if idx >= r.numQuantileBins {
				idx = r.numQuantileBins - 1
			}
			r.histograms[j][idx]++
		}
	}
}

func (r *runningQuantileStats) computeQuantiles() [][]float64 {
	results := make([][]float64, len(r.quantileList))
	for qi, q := range r.quantileList {
		targetCount := q * float64(r.count)
		values := make([]float64, len(r.histograms))
		for i, hist := range r.histograms {
			values[i] = computeSingleQuantile(hist, r.binEdges[i], targetCount)
		}
		results[qi] = values
	}
	return results
}

func computeSingleQuantile(hist, edges []float64, targetCount float64) float64 {
	cumsum := make([]float64, len(hist))
	total := 0.0
	for i, v := range hist {
		total += v
		cumsum[i] = total
	}
	idx := searchSortedFloat(cumsum, targetCount)
	if idx == 0 {
		return edges[0]
	}
	if idx >= len(cumsum) {
		return edges[len(edges)-1]
	}
	countBefore := cumsum[idx-1]
	countInBin := cumsum[idx] - countBefore
	if countInBin == 0 {
		return edges[idx]
	}
	fraction := (targetCount - countBefore) / countInBin
	return edges[idx] + fraction*(edges[idx+1]-edges[idx])
}

func estimateNumSamples(datasetLen int) int {
	const minNumSamples = 100
	const maxNumSamples = 10_000
	const power = 0.75
	if datasetLen < minNumSamples {
		return datasetLen
	}
	samples := int(math.Pow(float64(datasetLen), power))
	if samples < minNumSamples {
		samples = minNumSamples
	}
	if samples > maxNumSamples {
		samples = maxNumSamples
	}
	return samples
}

func sampleIndices(dataLen int) []int {
	numSamples := estimateNumSamples(dataLen)
	if numSamples <= 1 {
		return []int{0}
	}
	out := make([]int, numSamples)
	for i := 0; i < numSamples; i++ {
		out[i] = int(math.Round(float64(i) * float64(dataLen-1) / float64(numSamples-1)))
	}
	return out
}

func computeVectorFeatureStats(rows [][]float32, keepdims bool) (FeatureStats, error) {
	if len(rows) == 0 {
		return FeatureStats{}, fmt.Errorf("empty feature rows")
	}
	matrix := make([][]float64, len(rows))
	for i, row := range rows {
		matrix[i] = float32SliceToFloat64(row)
	}
	return featureStatsFromMatrix(matrix, int64(len(rows)), keepdims, false, false)
}

func computeScalarFloatFeatureStats(values []float32) (FeatureStats, error) {
	matrix := make([][]float64, len(values))
	for i, v := range values {
		matrix[i] = []float64{float64(v)}
	}
	return featureStatsFromMatrix(matrix, int64(len(values)), true, false, false)
}

func computeScalarFloat64FeatureStats(values []float64) (FeatureStats, error) {
	matrix := make([][]float64, len(values))
	for i, v := range values {
		matrix[i] = []float64{v}
	}
	return featureStatsFromMatrix(matrix, int64(len(values)), true, false, false)
}

func computeScalarIntFeatureStats(values []int64) (FeatureStats, error) {
	matrix := make([][]float64, len(values))
	for i, v := range values {
		matrix[i] = []float64{float64(v)}
	}
	return featureStatsFromMatrix(matrix, int64(len(values)), true, false, true)
}

func computeBoolFeatureStats(rows [][]bool) (FeatureStats, error) {
	if len(rows) == 0 {
		return FeatureStats{}, fmt.Errorf("empty bool rows")
	}
	dim := len(rows[0])
	minVals := make([]bool, dim)
	maxVals := make([]bool, dim)
	for j := 0; j < dim; j++ {
		minVals[j] = true
		maxVals[j] = false
	}
	matrix := make([][]float64, len(rows))
	for i, row := range rows {
		matrix[i] = make([]float64, dim)
		for j := 0; j < dim; j++ {
			if row[j] {
				matrix[i][j] = 1
				maxVals[j] = true
			} else {
				matrix[i][j] = 0
				minVals[j] = false
			}
		}
	}
	numeric, err := featureStatsFromMatrix(matrix, int64(len(rows)), false, false, false)
	if err != nil {
		return FeatureStats{}, err
	}
	return FeatureStats{
		Min:   minVals,
		Max:   maxVals,
		Mean:  numeric.Mean,
		Std:   numeric.Std,
		Count: numeric.Count,
		Q01:   numeric.Q01,
		Q10:   numeric.Q10,
		Q50:   numeric.Q50,
		Q90:   numeric.Q90,
		Q99:   numeric.Q99,
	}, nil
}

func computeVideoFeatureStats(videoPath string, sourceFrameIndices []int, width, height int) (FeatureStats, error) {
	localSamples := sampleIndices(len(sourceFrameIndices))
	channels := make([][]float64, 3)
	for i := range channels {
		channels[i] = nil
	}
	sampleCount := 0
	for _, localIdx := range localSamples {
		sourceIdx := sourceFrameIndices[localIdx]
		frame, frameW, frameH, err := extractVideoFrameRGB(videoPath, sourceIdx, width, height)
		if err != nil {
			return FeatureStats{}, err
		}
		outW, outH := autoDownsampleSize(frameW, frameH)
		frame = downsampleFrameRGB(frame, frameW, frameH, outW, outH)
		pixels := frameToChannelPixels(frame, outW, outH)
		if sampleCount == 0 {
			channels = pixels
		} else {
			for c := 0; c < 3; c++ {
				channels[c] = append(channels[c], pixels[c]...)
			}
		}
		sampleCount++
	}
	matrix := make([][]float64, len(channels[0]))
	for i := range matrix {
		matrix[i] = []float64{channels[0][i], channels[1][i], channels[2][i]}
	}
	runner := newRunningQuantileStats(3)
	runner.update(matrix)
	raw, err := runner.statistics(int64(sampleCount))
	if err != nil {
		return FeatureStats{}, err
	}
	return imageFeatureStatsFromRaw(raw), nil
}

func featureStatsFromMatrix(matrix [][]float64, count int64, keepdims, isImage, isIntMinMax bool) (FeatureStats, error) {
	for _, row := range matrix {
		for _, v := range row {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return finiteColumnStats(matrix), nil
			}
		}
	}
	if len(matrix) < 2 {
		return basicFeatureStats(matrix, count, keepdims, isIntMinMax)
	}
	dim := len(matrix[0])
	runner := newRunningQuantileStats(dim)
	runner.update(matrix)
	raw, err := runner.statistics(count)
	if err != nil {
		return FeatureStats{}, err
	}
	stats := rawFeatureStatsToFeatureStats(raw, keepdims, isIntMinMax)
	return stats, nil
}

func basicFeatureStats(matrix [][]float64, count int64, keepdims, isIntMinMax bool) (FeatureStats, error) {
	if len(matrix) == 0 {
		return FeatureStats{}, fmt.Errorf("empty matrix")
	}
	dim := len(matrix[0])
	minVals := make([]float64, dim)
	maxVals := make([]float64, dim)
	meanVals := make([]float64, dim)
	for j := 0; j < dim; j++ {
		minVals[j] = matrix[0][j]
		maxVals[j] = matrix[0][j]
	}
	for _, row := range matrix {
		for j := 0; j < dim; j++ {
			if row[j] < minVals[j] {
				minVals[j] = row[j]
			}
			if row[j] > maxVals[j] {
				maxVals[j] = row[j]
			}
		}
	}
	for j := 0; j < dim; j++ {
		sum := 0.0
		for _, row := range matrix {
			sum += row[j]
		}
		meanVals[j] = sum / float64(len(matrix))
	}
	stdVals := make([]float64, dim)
	for j := 0; j < dim; j++ {
		sumSq := 0.0
		for _, row := range matrix {
			diff := row[j] - meanVals[j]
			sumSq += diff * diff
		}
		stdVals[j] = math.Sqrt(sumSq / float64(len(matrix)))
	}
	raw := map[string][]float64{
		"min": minVals, "max": maxVals, "mean": meanVals, "std": stdVals,
		"count": {float64(count)},
	}
	for _, q := range defaultQuantiles {
		key := fmt.Sprintf("q%02d", int(q*100))
		raw[key] = append([]float64(nil), meanVals...)
	}
	return rawFeatureStatsToFeatureStats(raw, keepdims, isIntMinMax), nil
}

func rawFeatureStatsToFeatureStats(raw map[string][]float64, keepdims, isIntMinMax bool) FeatureStats {
	minVals := append([]float64(nil), raw["min"]...)
	maxVals := append([]float64(nil), raw["max"]...)
	meanVals := append([]float64(nil), raw["mean"]...)
	stdVals := append([]float64(nil), raw["std"]...)
	if keepdims && len(meanVals) == 1 {
		// keep 1-element vectors for scalar features
	} else if !keepdims {
		// already per-dimension
	}
	var minAny, maxAny any = minVals, maxVals
	if isIntMinMax {
		minAny = float64SliceToInt64Slice(minVals)
		maxAny = float64SliceToInt64Slice(maxVals)
	}
	return FeatureStats{
		Min:   minAny,
		Max:   maxAny,
		Mean:  meanVals,
		Std:   stdVals,
		Count: []int64{int64(raw["count"][0])},
		Q01:   append([]float64(nil), raw["q01"]...),
		Q10:   append([]float64(nil), raw["q10"]...),
		Q50:   append([]float64(nil), raw["q50"]...),
		Q90:   append([]float64(nil), raw["q90"]...),
		Q99:   append([]float64(nil), raw["q99"]...),
	}
}

func imageFeatureStatsFromRaw(raw map[string][]float64) FeatureStats {
	normalize := func(vals []float64) [][][]float64 {
		out := make([][][]float64, len(vals))
		for i, v := range vals {
			out[i] = [][]float64{{v / 255.0}}
		}
		return out
	}
	return FeatureStats{
		Min:   normalize(raw["min"]),
		Max:   normalize(raw["max"]),
		Mean:  normalize(raw["mean"]),
		Std:   normalize(raw["std"]),
		Count: []int64{int64(raw["count"][0])},
		Q01:   normalize(raw["q01"]),
		Q10:   normalize(raw["q10"]),
		Q50:   normalize(raw["q50"]),
		Q90:   normalize(raw["q90"]),
		Q99:   normalize(raw["q99"]),
	}
}

type episodeFeatureData struct {
	obsStateRows     [][]float32
	actionRows       [][]float32
	rewardRows       [][]float32
	doneRows         [][]bool
	jointsRows       [][]float32
	rotLeftRows      [][]float32
	rotRightRows     [][]float32
	validRows        [][]bool
	detRows          [][]float32
	visRows          [][]float32
	slamRows         [][]float32
	rw2cRows         [][]float32
	tw2cRows         [][]float32
	rc2wRows         [][]float32
	tc2wRows         [][]float32
	tacLeftRows      [][]float32
	tacRightRows     [][]float32
	tacXLeftRows     [][]float32
	tacYLeftRows     [][]float32
	tacXRightRows    [][]float32
	tacYRightRows    [][]float32
	tacTsRows        [][]float64
	egoIMURows       [][]float32
	emfFTPosLRows    [][]float32
	emfFTPosRRows    [][]float32
	emfFTQuatLRows   [][]float32
	emfFTQuatRRows   [][]float32
	emfFTValLRows    [][]bool
	emfFTValRRows    [][]bool
	emfSkPosLRows    [][]float32
	emfSkPosRRows    [][]float32
	emfSkQuatLRows   [][]float32
	emfSkQuatRRows   [][]float32
	emfSkValLRows    [][]bool
	emfSkValRRows    [][]bool
	hasEMF           bool
	timestampValues  []float32
	frameIndexValues []int64
}

func placeholderVideoFeatureStats(frameCount int) FeatureStats {
	sampleCount := int64(estimateNumSamples(frameCount))
	channel := func(v float64) [][][]float64 {
		return [][][]float64{{{v}}, {{v}}, {{v}}}
	}
	return FeatureStats{
		Min:   channel(0),
		Max:   channel(1),
		Mean:  channel(0.5),
		Std:   channel(0),
		Count: []int64{sampleCount},
		Q01:   channel(0),
		Q10:   channel(0.1),
		Q50:   channel(0.5),
		Q90:   channel(0.9),
		Q99:   channel(1),
	}
}

func computeEpisodeFeatureStats(videoPath string, sourceFrameIndices []int, width, height, fps int, data episodeFeatureData, computeVideoStats bool) (map[string]FeatureStats, error) {
	out := make(map[string]FeatureStats)
	var err error

	if computeVideoStats {
		if out[imageKey], err = computeVideoFeatureStats(videoPath, sourceFrameIndices, width, height); err != nil {
			return nil, fmt.Errorf("video stats: %w", err)
		}
	} else {
		out[imageKey] = placeholderVideoFeatureStats(len(sourceFrameIndices))
	}
	vectorFeatures := map[string][][]float32{
		obsStateKey:        data.obsStateRows,
		actionKey:          data.actionRows,
		jointsKey:          data.jointsRows,
		rotmatsLeftKey:     data.rotLeftRows,
		rotmatsRightKey:    data.rotRightRows,
		handDetConfKey:     data.detRows,
		handVisConfKey:     data.visRows,
		slamPoseKey:        data.slamRows,
		rw2cKey:            data.rw2cRows,
		tw2cKey:            data.tw2cRows,
		rc2wKey:            data.rc2wRows,
		tc2wKey:            data.tc2wRows,
		tactileLeftKey:     data.tacLeftRows,
		tactileRightKey:    data.tacRightRows,
		tactileTFXLeftKey:  data.tacXLeftRows,
		tactileTFYLeftKey:  data.tacYLeftRows,
		tactileTFXRightKey: data.tacXRightRows,
		tactileTFYRightKey: data.tacYRightRows,
		egoIMUKey:          data.egoIMURows,
	}
	if data.hasEMF {
		vectorFeatures[emfFTPosLeftKey] = data.emfFTPosLRows
		vectorFeatures[emfFTPosRightKey] = data.emfFTPosRRows
		vectorFeatures[emfFTQuatLeftKey] = data.emfFTQuatLRows
		vectorFeatures[emfFTQuatRightKey] = data.emfFTQuatRRows
		vectorFeatures[emfSkPosLeftKey] = data.emfSkPosLRows
		vectorFeatures[emfSkPosRightKey] = data.emfSkPosRRows
		vectorFeatures[emfSkQuatLeftKey] = data.emfSkQuatLRows
		vectorFeatures[emfSkQuatRightKey] = data.emfSkQuatRRows
	}
	for key, rows := range vectorFeatures {
		if len(rows) == 0 || len(rows[0]) == 0 {
			continue
		}
		if out[key], err = computeVectorFeatureStats(rows, false); err != nil {
			return nil, fmt.Errorf("%s stats: %w", key, err)
		}
	}
	rewardMatrix := make([][]float32, len(data.rewardRows))
	for i, row := range data.rewardRows {
		rewardMatrix[i] = row
	}
	if out[rewardKey], err = computeVectorFeatureStats(rewardMatrix, false); err != nil {
		return nil, fmt.Errorf("%s stats: %w", rewardKey, err)
	}
	tacTSValues := make([]float64, len(data.tacTsRows))
	for i, row := range data.tacTsRows {
		tacTSValues[i] = row[0]
	}
	if out[tactileTimestampKey], err = computeScalarFloat64FeatureStats(tacTSValues); err != nil {
		return nil, fmt.Errorf("%s stats: %w", tactileTimestampKey, err)
	}
	if out[doneKey], err = computeBoolFeatureStats(data.doneRows); err != nil {
		return nil, fmt.Errorf("%s stats: %w", doneKey, err)
	}
	if out[handValidKey], err = computeBoolFeatureStats(data.validRows); err != nil {
		return nil, fmt.Errorf("%s stats: %w", handValidKey, err)
	}
	if data.hasEMF {
		if out[emfFTValidLeftKey], err = computeBoolFeatureStats(data.emfFTValLRows); err != nil {
			return nil, fmt.Errorf("%s stats: %w", emfFTValidLeftKey, err)
		}
		if out[emfFTValidRightKey], err = computeBoolFeatureStats(data.emfFTValRRows); err != nil {
			return nil, fmt.Errorf("%s stats: %w", emfFTValidRightKey, err)
		}
		if out[emfSkValidLeftKey], err = computeBoolFeatureStats(data.emfSkValLRows); err != nil {
			return nil, fmt.Errorf("%s stats: %w", emfSkValidLeftKey, err)
		}
		if out[emfSkValidRightKey], err = computeBoolFeatureStats(data.emfSkValRRows); err != nil {
			return nil, fmt.Errorf("%s stats: %w", emfSkValidRightKey, err)
		}
	}
	if out["timestamp"], err = computeScalarFloatFeatureStats(data.timestampValues); err != nil {
		return nil, fmt.Errorf("timestamp stats: %w", err)
	}
	intFeatures := map[string][]int64{
		"frame_index":   data.frameIndexValues,
		"episode_index": makeZeroInt64Slice(len(data.frameIndexValues)),
		"index":         append([]int64(nil), data.frameIndexValues...),
		"task_index":    makeZeroInt64Slice(len(data.frameIndexValues)),
	}
	for key, values := range intFeatures {
		if out[key], err = computeScalarIntFeatureStats(values); err != nil {
			return nil, fmt.Errorf("%s stats: %w", key, err)
		}
	}
	_ = fps
	return out, nil
}

func makeZeroInt64Slice(n int) []int64 {
	out := make([]int64, n)
	return out
}

func featureStatsToJSON(stats map[string]FeatureStats) map[string]any {
	out := make(map[string]any, len(stats))
	for key, ft := range stats {
		out[key] = map[string]any{
			"min":   ft.Min,
			"max":   ft.Max,
			"mean":  ft.Mean,
			"std":   ft.Std,
			"count": ft.Count,
			"q01":   ft.Q01,
			"q10":   ft.Q10,
			"q50":   ft.Q50,
			"q90":   ft.Q90,
			"q99":   ft.Q99,
		}
	}
	return out
}

func episodeStatsToParquetRow(stats map[string]FeatureStats) map[string]any {
	row := make(map[string]any)
	for feature, ft := range stats {
		row["stats/"+feature+"/min"] = statsValueForParquet(feature, ft.Min)
		row["stats/"+feature+"/max"] = statsValueForParquet(feature, ft.Max)
		row["stats/"+feature+"/mean"] = statsValueForParquet(feature, ft.Mean)
		row["stats/"+feature+"/std"] = statsValueForParquet(feature, ft.Std)
		row["stats/"+feature+"/count"] = statsValueForParquet(feature, ft.Count)
		row["stats/"+feature+"/q01"] = statsValueForParquet(feature, ft.Q01)
		row["stats/"+feature+"/q10"] = statsValueForParquet(feature, ft.Q10)
		row["stats/"+feature+"/q50"] = statsValueForParquet(feature, ft.Q50)
		row["stats/"+feature+"/q90"] = statsValueForParquet(feature, ft.Q90)
		row["stats/"+feature+"/q99"] = statsValueForParquet(feature, ft.Q99)
	}
	return row
}

func statsValueForParquet(feature string, v any) any {
	if feature == imageKey {
		return imageStatsForParquet(v)
	}
	switch vv := v.(type) {
	case []float64:
		return float64PtrSlice(vv)
	case []bool:
		return boolPtrSlice(vv)
	case []int64:
		return int64PtrSlice(vv)
	default:
		return v
	}
}

func float64PtrSlice(vals []float64) []*float64 {
	out := make([]*float64, len(vals))
	for i, v := range vals {
		x := v
		out[i] = &x
	}
	return out
}

func int64PtrSlice(vals []int64) []*int64 {
	out := make([]*int64, len(vals))
	for i, v := range vals {
		x := v
		out[i] = &x
	}
	return out
}

func imageStatsForParquet(v any) any {
	vals, ok := v.([][][]float64)
	if !ok {
		return v
	}
	out := make([][][]*float64, len(vals))
	for i, plane := range vals {
		out[i] = make([][]*float64, len(plane))
		for j, row := range plane {
			out[i][j] = make([]*float64, len(row))
			for k, val := range row {
				x := val
				out[i][j][k] = &x
			}
		}
	}
	return out
}

func extractVideoFrameRGB(videoPath string, frameIndex, width, height int) ([]byte, int, int, error) {
	filter := fmt.Sprintf("select=eq(n\\,%d)", frameIndex)
	cmd := exec.Command(
		"ffmpeg", "-hide_banner", "-loglevel", "error",
		"-i", videoPath,
		"-vf", filter,
		"-vframes", "1",
		"-f", "rawvideo",
		"-pix_fmt", "rgb24",
		"pipe:1",
	)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, 0, 0, fmt.Errorf("ffmpeg frame %d: %w: %s", frameIndex, err, strings.TrimSpace(stderr.String()))
	}
	if width > 0 && height > 0 && len(out) == width*height*3 {
		return out, width, height, nil
	}
	if width > 0 && height > 0 && len(out) != width*height*3 {
		return nil, 0, 0, fmt.Errorf("ffmpeg frame %d: got %d bytes, want %d", frameIndex, len(out), width*height*3)
	}
	// Fall back to inferring dimensions from byte length when probe metadata is missing.
	if len(out)%3 != 0 {
		return nil, 0, 0, fmt.Errorf("ffmpeg frame %d: invalid rgb byte length %d", frameIndex, len(out))
	}
	pixels := len(out) / 3
	if width > 0 {
		height = pixels / width
	} else if height > 0 {
		width = pixels / height
	} else {
		width = int(math.Round(math.Sqrt(float64(pixels))))
		height = pixels / width
	}
	if width*height*3 != len(out) {
		return nil, 0, 0, fmt.Errorf("ffmpeg frame %d: cannot infer dimensions from %d bytes", frameIndex, len(out))
	}
	return out, width, height, nil
}

func autoDownsampleSize(width, height int) (int, int) {
	const maxSizeThreshold = 300
	const targetSize = 150
	if max(width, height) < maxSizeThreshold {
		return width, height
	}
	factor := width / targetSize
	if height > width {
		factor = height / targetSize
	}
	if factor < 1 {
		factor = 1
	}
	return width / factor, height / factor
}

func downsampleFrameRGB(frame []byte, width, height, outW, outH int) []byte {
	if width == outW && height == outH {
		return frame
	}
	factorX := width / outW
	factorY := height / outH
	if factorX < 1 {
		factorX = 1
	}
	if factorY < 1 {
		factorY = 1
	}
	out := make([]byte, outW*outH*3)
	for y := 0; y < outH; y++ {
		srcY := y * factorY
		for x := 0; x < outW; x++ {
			srcX := x * factorX
			srcIdx := (srcY*width + srcX) * 3
			dstIdx := (y*outW + x) * 3
			copy(out[dstIdx:dstIdx+3], frame[srcIdx:srcIdx+3])
		}
	}
	return out
}

func frameToChannelPixels(frame []byte, width, height int) [][]float64 {
	channels := make([][]float64, 3)
	for c := 0; c < 3; c++ {
		channels[c] = make([]float64, 0, width*height)
	}
	stride := width * 3
	for y := 0; y < height; y++ {
		rowStart := y * stride
		for x := 0; x < width; x++ {
			i := rowStart + x*3
			channels[0] = append(channels[0], float64(frame[i]))
			channels[1] = append(channels[1], float64(frame[i+1]))
			channels[2] = append(channels[2], float64(frame[i+2]))
		}
	}
	return channels
}

func linspace(start, end float64, count int) []float64 {
	if count <= 1 {
		return []float64{start}
	}
	out := make([]float64, count)
	step := (end - start) / float64(count-1)
	for i := 0; i < count; i++ {
		out[i] = start + step*float64(i)
	}
	return out
}

func searchSorted(edges []float64, value float64) int {
	for i, edge := range edges {
		if value < edge {
			return i
		}
	}
	return len(edges)
}

func searchSortedFloat(values []float64, target float64) int {
	for i, v := range values {
		if v >= target {
			return i
		}
	}
	return len(values)
}

func columnMean(batch [][]float64, dim int) []float64 {
	out := make([]float64, dim)
	for _, row := range batch {
		for j := 0; j < dim; j++ {
			out[j] += row[j]
		}
	}
	for j := 0; j < dim; j++ {
		out[j] /= float64(len(batch))
	}
	return out
}

func columnMeanSquares(batch [][]float64, dim int) []float64 {
	out := make([]float64, dim)
	for _, row := range batch {
		for j := 0; j < dim; j++ {
			out[j] += row[j] * row[j]
		}
	}
	for j := 0; j < dim; j++ {
		out[j] /= float64(len(batch))
	}
	return out
}

func float32SliceToFloat64(in []float32) []float64 {
	out := make([]float64, len(in))
	for i, v := range in {
		out[i] = float64(v)
	}
	return out
}

func float64SliceToInt64Slice(in []float64) []int64 {
	out := make([]int64, len(in))
	for i, v := range in {
		out[i] = int64(math.Round(v))
	}
	return out
}
