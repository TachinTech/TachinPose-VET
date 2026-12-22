package main

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strings"

	"strconv"
)

// alignIMUToTimestamps linearly interpolates gyro/accel onto target timestamps (seconds).
// Returns rows as [gx,gy,gz,ax,ay,az] float64 per target time.
func alignIMUToTimestamps(imu *imuTable, targetTs []float64) ([][]float64, error) {
	if imu == nil || len(imu.timestampsSec) == 0 {
		return nil, fmt.Errorf("empty imu table")
	}
	if len(targetTs) == 0 {
		return nil, fmt.Errorf("empty target timestamps")
	}
	cols := map[string]int{}
	for i, h := range imu.headers {
		cols[h] = i
	}
	needed := []string{"gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"}
	idxs := make([]int, len(needed))
	for i, name := range needed {
		j, ok := cols[name]
		if !ok {
			// Accept short names used by some exporters.
			alt := map[string]string{
				"gyro_x": "gx", "gyro_y": "gy", "gyro_z": "gz",
				"accel_x": "ax", "accel_y": "ay", "accel_z": "az",
			}
			j, ok = cols[alt[name]]
			if !ok {
				return nil, fmt.Errorf("imu missing column %s", name)
			}
		}
		idxs[i] = j
	}

	x := imu.timestampsSec
	series := make([][]float64, 6)
	for c := 0; c < 6; c++ {
		series[c] = make([]float64, len(x))
		for i := range x {
			series[c][i] = imu.rows[i][idxs[c]]
		}
	}

	out := make([][]float64, len(targetTs))
	j := 0
	n := len(x) - 1
	for ti, v := range targetTs {
		row := make([]float64, 6)
		var i0 int
		var frac float64
		extrapLeft, extrapRight := false, false
		switch {
		case n == 0 || v < x[0]:
			extrapLeft = true
		case v > x[n]:
			extrapRight = true
		default:
			for j < n && x[j+1] < v {
				j++
			}
			i0 = j
			denom := x[j+1] - x[j]
			if denom != 0 {
				frac = (v - x[j]) / denom
			}
		}
		for c := 0; c < 6; c++ {
			y := series[c]
			switch {
			case extrapLeft:
				row[c] = imuLinearExtrap(x, y, v, true)
			case extrapRight:
				row[c] = imuLinearExtrap(x, y, v, false)
			default:
				row[c] = y[i0] + (y[i0+1]-y[i0])*frac
			}
		}
		out[ti] = row
	}
	return out, nil
}

func imuLinearExtrap(x, y []float64, v float64, left bool) float64 {
	n := len(x)
	if n == 0 {
		return 0
	}
	if n == 1 || math.IsNaN(y[0]) {
		return y[0]
	}
	if left {
		dx := x[1] - x[0]
		if dx == 0 {
			return y[0]
		}
		return y[0] + (y[1]-y[0])/dx*(v-x[0])
	}
	dx := x[n-1] - x[n-2]
	if dx == 0 {
		return y[n-1]
	}
	return y[n-1] + (y[n-1]-y[n-2])/dx*(v-x[n-1])
}

func writeAlignedIMUCSV(path string, targetTs []float64, rows [][]float64) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	if err := w.Write([]string{
		"timestamp_ns", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z",
	}); err != nil {
		return err
	}
	for i, ts := range targetTs {
		r := rows[i]
		rec := []string{
			strconv.FormatInt(int64(math.Round(ts*1e9)), 10),
			strconv.FormatFloat(r[0], 'f', 9, 64),
			strconv.FormatFloat(r[1], 'f', 9, 64),
			strconv.FormatFloat(r[2], 'f', 9, 64),
			strconv.FormatFloat(r[3], 'f', 9, 64),
			strconv.FormatFloat(r[4], 'f', 9, 64),
			strconv.FormatFloat(r[5], 'f', 9, 64),
		}
		if err := w.Write(rec); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

// AlignIMUCSV exports local IMU samples onto the stereo timeline.
func AlignIMUCSV(inputPath, outputPath string, targetTs []float64) error {
	input, err := os.Open(inputPath)
	if err != nil {
		return err
	}
	defer input.Close()
	imu, err := parseIMUCSV(input, inputPath)
	if err != nil {
		return err
	}
	rows, err := alignIMUToTimestamps(imu, targetTs)
	if err != nil {
		return err
	}
	return writeAlignedIMUCSV(outputPath, targetTs, rows)
}

type imuTable struct {
	headers       []string
	timestampsSec []float64
	rows          [][]float64
}

func parseIMUCSV(reader io.Reader, objectKey string) (*imuTable, error) {
	c := csv.NewReader(reader)
	rows, err := c.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(rows) < 2 {
		return nil, fmt.Errorf("imu csv rows too short: %s", objectKey)
	}
	headers := rows[0]
	tsIdx := -1
	for i, h := range headers {
		if strings.TrimSpace(h) == "timestamp_ns" {
			tsIdx = i
			break
		}
	}
	if tsIdx < 0 {
		return nil, errors.New("imu csv missing timestamp_ns")
	}
	out := &imuTable{
		headers:       headers,
		timestampsSec: make([]float64, 0, len(rows)-1),
		rows:          make([][]float64, 0, len(rows)-1),
	}
	for _, row := range rows[1:] {
		if len(row) == 0 || tsIdx >= len(row) {
			continue
		}
		tsNS, err := strconv.ParseFloat(strings.TrimSpace(row[tsIdx]), 64)
		if err != nil {
			continue
		}
		vals := make([]float64, len(headers))
		for i := range headers {
			if i >= len(row) {
				vals[i] = math.NaN()
				continue
			}
			if i == tsIdx {
				vals[i] = tsNS
				continue
			}
			v, err := strconv.ParseFloat(strings.TrimSpace(row[i]), 64)
			if err != nil {
				vals[i] = math.NaN()
			} else {
				vals[i] = v
			}
		}
		out.timestampsSec = append(out.timestampsSec, tsNS/1e9)
		out.rows = append(out.rows, vals)
	}
	return out, nil
}
