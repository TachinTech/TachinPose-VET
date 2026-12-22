package lerobot

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"

	"gonum.org/v1/gonum/mat"
)

// structuredCalibration describes the effective inference geometry in Flash field
// names. Keep the native NPZ keys available to clients that read older exports.
func structuredCalibration(static map[string]any, inputDir string) map[string]any {
	widthHeight, ok := static["image_size"].([]int64)
	if !ok || len(widthHeight) != 2 || widthHeight[0] <= 0 || widthHeight[1] <= 0 {
		return nil
	}
	calib := make(map[string]any)
	for _, eye := range []string{"cam0", "cam1"} {
		k := calibrationNumbers(static["K_"+eye], 9)
		d := calibrationNumbers(static["D_"+eye], 4)
		if k == nil || d == nil || k[0] <= 0 || k[4] <= 0 {
			return nil
		}
		calib[eye+"_intrinsics"] = map[string]any{
			"distortion_model": "kb4",
			"fx":               k[0], "fy": k[4], "cx": k[2], "cy": k[5],
			"coefficients":    map[string]float64{"k1": d[0], "k2": d[1], "k3": d[2], "k4": d[3]},
			"image_transform": map[string]any{"output_size": widthHeight},
		}
	}

	cam0 := calibrationNumbers(static["T_cam0_rig"], 16)
	cam1 := calibrationNumbers(static["T_cam1_rig"], 16)
	rig := calibrationNumbers(static["T_body_rig"], 16)
	if cam0 == nil || cam1 == nil || rig == nil {
		return nil
	}
	a, b := mat.NewDense(4, 4, cam0), mat.NewDense(4, 4, cam1)
	var rigToCam0, rigToCam1 mat.Dense
	if rigToCam0.Inverse(a) != nil || rigToCam1.Inverse(b) != nil {
		return nil
	}
	var cam1FromCam0, cam0FromCam1, bodyFromCam0 mat.Dense
	cam1FromCam0.Mul(&rigToCam1, a)
	cam0FromCam1.Mul(&rigToCam0, b)
	bodyFromCam0.Mul(mat.NewDense(4, 4, rig), a)
	calib["T_cam1_cam0"] = calibrationMatrix(&cam1FromCam0)
	calib["T_cam0_cam1"] = calibrationMatrix(&cam0FromCam1)
	calib["T_body_cam0"] = calibrationMatrix(&bodyFromCam0)
	t := mat.Col(nil, 3, &cam1FromCam0)
	calib["baseline_m"] = math.Hypot(math.Hypot(t[0], t[1]), t[2])

	if imu := calibrationNumbers(static["T_imu_cam0"], 16); imu != nil {
		calib["T_imu_cam0"] = calibrationMatrix(mat.NewDense(4, 4, imu))
	}
	var meta struct {
		Source struct {
			Kind      string `json:"source"`
			Bundle    string `json:"bundle"`
			BodyFrame string `json:"body_frame"`
		} `json:"calibration_source"`
	}
	raw, err := os.ReadFile(filepath.Join(inputDir, "infer_meta.json"))
	if err == nil && json.Unmarshal(raw, &meta) == nil {
		source := meta.Source
		if _, hasIMU := calib["T_imu_cam0"]; !hasIMU &&
			(source.BodyFrame == "recording_imu" ||
				(source.Kind == "platform_fallback" && source.Bundle == "sdk_20261116_1600x1200")) {
			calib["T_imu_cam0"] = calib["T_body_cam0"]
		}
	}
	return calib
}

func calibrationNumbers(value any, count int) []float64 {
	values, ok := value.([]float64)
	if single, isFloat32 := value.([]float32); isFloat32 {
		values, ok = make([]float64, len(single)), true
		for i, v := range single {
			values[i] = float64(v)
		}
	}
	if !ok || len(values) != count {
		return nil
	}
	for _, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil
		}
	}
	return values
}

func calibrationMatrix(m mat.Matrix) [][]float64 {
	rows := make([][]float64, 4)
	for i := range rows {
		rows[i] = mat.Row(nil, i, m)
	}
	return rows
}
