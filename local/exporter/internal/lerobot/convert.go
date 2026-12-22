package lerobot

// Package lerobot converts Tachin segment exports to LeRobot v3 layout.
//
// Stats: vector features (state, action, tactile, etc.) are always computed from
// in-memory frame rows. observation.images.main stats default to fast placeholders
// (no ffmpeg frame sampling); set ConvertOptions.ComputeVideoStats or env
// LEROBOT_COMPUTE_VIDEO_STATS=true for full video stats before policy training.

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"codeberg.org/sbinet/npyio/npz"
	"github.com/parquet-go/parquet-go"
	"os/exec"
)

const (
	imageKey             = "observation.images.main"
	imageKeyCam0         = "observation.images.cam0"
	imageKeyCam1         = "observation.images.cam1"
	obsStateKey          = "observation.state"
	actionKey            = "action"
	rewardKey            = "next.reward"
	doneKey              = "next.done"
	jointsKey            = "observation.joints"
	rotmatsLeftKey       = "observation.rotmats_left"
	rotmatsRightKey      = "observation.rotmats_right"
	handValidKey         = "observation.hand_valid"
	handDetConfKey       = "observation.hand_det_conf"
	handVisConfKey       = "observation.hand_vis_conf"
	slamPoseKey          = "observation.slam_pose"
	rw2cKey              = "observation.R_w2c"
	tw2cKey              = "observation.t_w2c"
	rc2wKey              = "observation.R_c2w"
	tc2wKey              = "observation.t_c2w"
	tactileLeftKey       = "observation.tactile_left"
	tactileRightKey      = "observation.tactile_right"
	tactileTFXLeftKey    = "observation.tactile_tf_x_left"
	tactileTFYLeftKey    = "observation.tactile_tf_y_left"
	tactileTFXRightKey   = "observation.tactile_tf_x_right"
	tactileTFYRightKey   = "observation.tactile_tf_y_right"
	tactileTimestampKey  = "observation.tactile_timestamp"
	defaultActionMode    = "joints"
	defaultOutputSubpath = "lerobot"
)

var tactileSensorKeys = []string{
	"tactile_0", "tactile_1", "tactile_2",
	"tactile_3", "tactile_4", "tactile_5",
	"tactile_7", "tactile_8", "tactile_9",
	"tactile_11", "tactile_12", "tactile_13",
	"tactile_15", "tactile_16", "tactile_18",
}

type ConvertOptions struct {
	ActionMode     string
	UseSegmentTrim bool
	MaxFrames      int
	TaskOverride   string
	// GloveModel is "standard" or "pro". Empty = detect from EMF aligned files.
	GloveModel string
	// StereoFrameMap maps each pose row to the two source video frame indices.
	// Full-recorder sessions can supply the exact pairing used by offline inference.
	StereoFrameMap [][2]int
	// ComputeVideoStats controls whether observation.images.main stats are sampled
	// from video via ffmpeg (~139 extractions per segment). Default false (fast mode):
	// suitable for visualization/archival. Set true before policy training if image
	// stats fidelity matters; vector stats are always computed from in-memory frames.
	ComputeVideoStats bool
}

type ConvertResult struct {
	OutputDir   string
	FrameCount  int
	FPS         int
	SegmentTask string
}

type floatArray struct {
	shape []int
	data  []float32
}

type boolArray struct {
	shape []int
	data  []bool
}

type worldPoseData struct {
	soma15      bool
	extraFloats map[string]floatArray
	slamValid   boolArray
	timestampNS []int64
	joints      floatArray
	rotmats     floatArray
	valid       boolArray
	detConf     floatArray
	visConf     floatArray
	slamTraj    floatArray
	rw2c        floatArray
	tw2c        floatArray
	rc2w        floatArray
	tc2w        floatArray
	slamScale   float64
	slamTstamp  rawNPZArray
	slamDisps   rawNPZArray
	staticCalib map[string]any
}

type tactileData struct {
	timestamps []float64
	arrays     map[string]floatArray
}

type parquetFrameRow struct {
	PoseExtra             map[string]any
	ObservationState      []float32 `parquet:"observation.state,list,optional" parquet-element:"element,optional"`
	Action                []float32 `parquet:"action,list,optional" parquet-element:"element,optional"`
	NextReward            *float32  `parquet:"next.reward,optional"`
	NextDone              *bool     `parquet:"next.done,optional"`
	ObservationJoints     []float32 `parquet:"observation.joints,list,optional" parquet-element:"element,optional"`
	ObservationRotmatsL   []float32 `parquet:"observation.rotmats_left,list,optional" parquet-element:"element,optional"`
	ObservationRotmatsR   []float32 `parquet:"observation.rotmats_right,list,optional" parquet-element:"element,optional"`
	ObservationHandValid  []bool    `parquet:"observation.hand_valid,list,optional" parquet-element:"element,optional"`
	ObservationDetConf    []float32 `parquet:"observation.hand_det_conf,list,optional" parquet-element:"element,optional"`
	ObservationVisConf    []float32 `parquet:"observation.hand_vis_conf,list,optional" parquet-element:"element,optional"`
	ObservationSlamPose   []float32 `parquet:"observation.slam_pose,list,optional" parquet-element:"element,optional"`
	ObservationRW2C       []float32 `parquet:"observation.R_w2c,list,optional" parquet-element:"element,optional"`
	ObservationTW2C       []float32 `parquet:"observation.t_w2c,list,optional" parquet-element:"element,optional"`
	ObservationRC2W       []float32 `parquet:"observation.R_c2w,list,optional" parquet-element:"element,optional"`
	ObservationTC2W       []float32 `parquet:"observation.t_c2w,list,optional" parquet-element:"element,optional"`
	ObservationTactileL   []float32 `parquet:"observation.tactile_left,list,optional" parquet-element:"element,optional"`
	ObservationTactileR   []float32 `parquet:"observation.tactile_right,list,optional" parquet-element:"element,optional"`
	ObservationTactileXL  []float32 `parquet:"observation.tactile_tf_x_left,list,optional" parquet-element:"element,optional"`
	ObservationTactileYL  []float32 `parquet:"observation.tactile_tf_y_left,list,optional" parquet-element:"element,optional"`
	ObservationTactileXR  []float32 `parquet:"observation.tactile_tf_x_right,list,optional" parquet-element:"element,optional"`
	ObservationTactileYR  []float32 `parquet:"observation.tactile_tf_y_right,list,optional" parquet-element:"element,optional"`
	ObservationTacTS      *float64  `parquet:"observation.tactile_timestamp,optional"`
	ObservationEgoIMU     []float32 `parquet:"observation.ego_imu,list,optional" parquet-element:"element,optional"`
	ObservationEmfFTPosL  []float32 `parquet:"observation.emf_fingertip_pos_left,list,optional" parquet-element:"element,optional"`
	ObservationEmfFTPosR  []float32 `parquet:"observation.emf_fingertip_pos_right,list,optional" parquet-element:"element,optional"`
	ObservationEmfFTQuatL []float32 `parquet:"observation.emf_fingertip_quat_left,list,optional" parquet-element:"element,optional"`
	ObservationEmfFTQuatR []float32 `parquet:"observation.emf_fingertip_quat_right,list,optional" parquet-element:"element,optional"`
	ObservationEmfFTValL  []bool    `parquet:"observation.emf_fingertip_valid_left,list,optional" parquet-element:"element,optional"`
	ObservationEmfFTValR  []bool    `parquet:"observation.emf_fingertip_valid_right,list,optional" parquet-element:"element,optional"`
	ObservationEmfSkPosL  []float32 `parquet:"observation.emf_skeleton_pos_left,list,optional" parquet-element:"element,optional"`
	ObservationEmfSkPosR  []float32 `parquet:"observation.emf_skeleton_pos_right,list,optional" parquet-element:"element,optional"`
	ObservationEmfSkQuatL []float32 `parquet:"observation.emf_skeleton_quat_left,list,optional" parquet-element:"element,optional"`
	ObservationEmfSkQuatR []float32 `parquet:"observation.emf_skeleton_quat_right,list,optional" parquet-element:"element,optional"`
	ObservationEmfSkValL  []bool    `parquet:"observation.emf_skeleton_valid_left,list,optional" parquet-element:"element,optional"`
	ObservationEmfSkValR  []bool    `parquet:"observation.emf_skeleton_valid_right,list,optional" parquet-element:"element,optional"`
	Timestamp             *float32  `parquet:"timestamp,optional"`
	FrameIndex            *int64    `parquet:"frame_index,optional"`
	EpisodeIndex          *int64    `parquet:"episode_index,optional"`
	Index                 *int64    `parquet:"index,optional"`
	TaskIndex             *int64    `parquet:"task_index,optional"`
}

type parquetTaskRow struct {
	TaskIndex *int64  `parquet:"task_index,optional"`
	Index     *string `parquet:"__index_level_0__,optional"`
}

func ConvertSegment(inputDir, outputDir string, opts ConvertOptions) (*ConvertResult, error) {
	if strings.TrimSpace(inputDir) == "" {
		return nil, fmt.Errorf("input directory is required")
	}
	if strings.TrimSpace(outputDir) == "" {
		outputDir = filepath.Join(inputDir, defaultOutputSubpath)
	}
	actionMode := strings.TrimSpace(opts.ActionMode)
	if actionMode == "" {
		actionMode = defaultActionMode
	}
	if actionMode != "joints" && actionMode != "next_joints" && actionMode != "delta_joints" {
		return nil, fmt.Errorf("unsupported action mode: %s", actionMode)
	}

	videoPath, cam0Path, cam1Path, err := resolveSegmentVideoPaths(inputDir)
	if err != nil {
		return nil, err
	}
	worldPosePath := filepath.Join(inputDir, "WorldPose.npz")
	leftPath := filepath.Join(inputDir, "left_aligned.npz")
	rightPath := filepath.Join(inputDir, "right_aligned.npz")
	for _, p := range []string{worldPosePath, leftPath, rightPath} {
		if _, err := os.Stat(p); err != nil {
			return nil, fmt.Errorf("missing required file %s: %w", p, err)
		}
	}

	segmentInfo := loadJSONIfExists(filepath.Join(inputDir, "segment_info.json"))
	metaData := loadJSONIfExists(filepath.Join(inputDir, "meta_data.json"))
	task := opts.TaskOverride
	if task == "" {
		if v, ok := segmentInfo["task"].(string); ok && strings.TrimSpace(v) != "" {
			task = strings.TrimSpace(v)
		} else {
			task = "unknown_task"
		}
	}

	wp, err := loadWorldPose(worldPosePath)
	if err != nil {
		return nil, err
	}
	if wp.soma15 {
		if err := verifySOMA15Metadata(inputDir, worldPosePath, wp.joints.shape[1]); err != nil {
			return nil, err
		}
	}
	left, err := loadTactile(leftPath)
	if err != nil {
		return nil, err
	}
	right, err := loadTactile(rightPath)
	if err != nil {
		return nil, err
	}
	gloveModel := detectGloveModel(inputDir, opts.GloveModel)
	hasEMF := gloveModel == "pro"
	var emfData *emfEpisodeData
	if hasEMF {
		emfData, err = loadEMFEpisode(inputDir)
		if err != nil {
			return nil, fmt.Errorf("load EMF aligned: %w", err)
		}
	}

	videoInfo, err := probeVideo(videoPath)
	if err != nil {
		return nil, err
	}
	tactileLeftFrames := len(left.timestamps)
	tactileRightFrames := len(right.timestamps)
	// ffprobe nb_frames can drift by +/-1 (or occasionally +/-2) depending on container/indexing.
	// Treat video metadata as a soft check to catch major stale-file mismatches.
	sourceVideoFrames := videoInfo.frames
	if counted, err := countVideoFrames(videoPath); err == nil && counted > 0 {
		sourceVideoFrames = counted
	}
	numFrames, err := wp.reconcileFrames(tactileLeftFrames, tactileRightFrames, sourceVideoFrames)
	if err != nil {
		return nil, err
	}

	start, end, err := frameRangeFromSegment(numFrames, videoInfo.fps, segmentInfo, opts.UseSegmentTrim)
	if err != nil {
		return nil, err
	}
	frameIndices := make([]int, 0, end-start)
	for i := start; i < end; i++ {
		frameIndices = append(frameIndices, i)
	}
	if opts.MaxFrames > 0 && opts.MaxFrames < len(frameIndices) {
		frameIndices = frameIndices[:opts.MaxFrames]
	}
	if len(frameIndices) == 0 {
		return nil, fmt.Errorf("no frames to convert")
	}

	stateDim := len(buildHandState(wp, frameIndices[0]))
	actionDim := len(buildActionVector(wp, frameIndices[0], actionMode))
	jointsDim := wp.jointsDimPerHand() * 2
	rotDim := wp.rotmatsDimPerHand()
	slamDim := flatDim(wp.slamTraj.shape[1:])
	rw2cDim := flatDim(wp.rw2c.shape[1:])
	tw2cDim := flatDim(wp.tw2c.shape[1:])
	rc2wDim := flatDim(wp.rc2w.shape[1:])
	tc2wDim := flatDim(wp.tc2w.shape[1:])

	n := len(frameIndices)
	obsStateRows := make([][]float32, n)
	actionRows := make([][]float32, n)
	rewardRows := make([][]float32, n)
	doneRows := make([][]bool, n)
	jointsRows := make([][]float32, n)
	rotLeftRows := make([][]float32, n)
	rotRightRows := make([][]float32, n)
	validRows := make([][]bool, n)
	detRows := make([][]float32, n)
	visRows := make([][]float32, n)
	slamRows := make([][]float32, n)
	rw2cRows := make([][]float32, n)
	tw2cRows := make([][]float32, n)
	rc2wRows := make([][]float32, n)
	tc2wRows := make([][]float32, n)
	tacLeftRows := make([][]float32, n)
	tacRightRows := make([][]float32, n)
	tacXLeftRows := make([][]float32, n)
	tacYLeftRows := make([][]float32, n)
	tacXRightRows := make([][]float32, n)
	tacYRightRows := make([][]float32, n)
	tacTsRows := make([][]float64, n)
	egoIMURows := make([][]float32, n)
	var (
		emfFTPosLRows, emfFTPosRRows   [][]float32
		emfFTQuatLRows, emfFTQuatRRows [][]float32
		emfFTValLRows, emfFTValRRows   [][]bool
		emfSkPosLRows, emfSkPosRRows   [][]float32
		emfSkQuatLRows, emfSkQuatRRows [][]float32
		emfSkValLRows, emfSkValRRows   [][]bool
	)
	if hasEMF {
		emfFTPosLRows = make([][]float32, n)
		emfFTPosRRows = make([][]float32, n)
		emfFTQuatLRows = make([][]float32, n)
		emfFTQuatRRows = make([][]float32, n)
		emfFTValLRows = make([][]bool, n)
		emfFTValRRows = make([][]bool, n)
		emfSkPosLRows = make([][]float32, n)
		emfSkPosRRows = make([][]float32, n)
		emfSkQuatLRows = make([][]float32, n)
		emfSkQuatRRows = make([][]float32, n)
		emfSkValLRows = make([][]bool, n)
		emfSkValRRows = make([][]bool, n)
	}
	frameIndexValues := make([]int64, n)
	fpsOut := int(math.Round(videoInfo.fps))
	if fpsOut <= 0 {
		fpsOut = 30
	}
	alignedIMU, err := loadAlignedEgoIMU(filepath.Join(inputDir, "ego_imu_aligned.csv"), numFrames)
	if err != nil {
		return nil, fmt.Errorf("load ego_imu_aligned: %w", err)
	}

	for localIdx, frameIdx := range frameIndices {
		obsStateRows[localIdx] = buildHandState(wp, frameIdx)
		actionRows[localIdx] = buildActionVector(wp, frameIdx, actionMode)
		rewardRows[localIdx] = []float32{0}
		if localIdx == len(frameIndices)-1 {
			doneRows[localIdx] = []bool{true}
		} else {
			doneRows[localIdx] = []bool{false}
		}
		jointsRows[localIdx] = flattenJoints(wp, frameIdx)
		rotLeftRows[localIdx] = flattenHand(wp.rotmats, 0, frameIdx)
		rotRightRows[localIdx] = flattenHand(wp.rotmats, 1, frameIdx)
		if isHandValid(wp.valid, 0, frameIdx) {
			validRows[localIdx] = []bool{true, false}
		} else {
			validRows[localIdx] = []bool{false, false}
		}
		if isHandValid(wp.valid, 1, frameIdx) {
			validRows[localIdx][1] = true
		}
		if !wp.soma15 {
			detRows[localIdx] = []float32{value2D(wp.detConf, 0, frameIdx), value2D(wp.detConf, 1, frameIdx)}
			visRows[localIdx] = []float32{value2D(wp.visConf, 0, frameIdx), value2D(wp.visConf, 1, frameIdx)}
		}
		slamRows[localIdx] = flattenFrame(wp.slamTraj, frameIdx)
		rw2cRows[localIdx] = flattenFrame(wp.rw2c, frameIdx)
		tw2cRows[localIdx] = flattenFrame(wp.tw2c, frameIdx)
		rc2wRows[localIdx] = flattenFrame(wp.rc2w, frameIdx)
		tc2wRows[localIdx] = flattenFrame(wp.tc2w, frameIdx)

		tacLeftRows[localIdx] = flattenTactilePrefix(left, frameIdx, "tactile_")
		tacRightRows[localIdx] = flattenTactilePrefix(right, frameIdx, "tactile_")
		tacXLeftRows[localIdx] = flattenTactilePrefix(left, frameIdx, "tf_tactile_x_")
		tacYLeftRows[localIdx] = flattenTactilePrefix(left, frameIdx, "tf_tactile_y_")
		tacXRightRows[localIdx] = flattenTactilePrefix(right, frameIdx, "tf_tactile_x_")
		tacYRightRows[localIdx] = flattenTactilePrefix(right, frameIdx, "tf_tactile_y_")
		tacTsRows[localIdx] = []float64{left.timestamps[frameIdx]}
		if frameIdx < len(alignedIMU) {
			egoIMURows[localIdx] = alignedIMU[frameIdx]
		} else {
			egoIMURows[localIdx] = make([]float32, 6)
		}
		if hasEMF {
			emfFTPosLRows[localIdx] = sliceFTPos(emfData.ftLeft, frameIdx)
			emfFTPosRRows[localIdx] = sliceFTPos(emfData.ftRight, frameIdx)
			emfFTQuatLRows[localIdx] = sliceFTQuat(emfData.ftLeft, frameIdx)
			emfFTQuatRRows[localIdx] = sliceFTQuat(emfData.ftRight, frameIdx)
			emfFTValLRows[localIdx] = sliceFTValid(emfData.ftLeft, frameIdx)
			emfFTValRRows[localIdx] = sliceFTValid(emfData.ftRight, frameIdx)
			emfSkPosLRows[localIdx] = sliceSkPos(emfData.skLeft, frameIdx)
			emfSkPosRRows[localIdx] = sliceSkPos(emfData.skRight, frameIdx)
			emfSkQuatLRows[localIdx] = sliceSkQuat(emfData.skLeft, frameIdx)
			emfSkQuatRRows[localIdx] = sliceSkQuat(emfData.skRight, frameIdx)
			emfSkValLRows[localIdx] = sliceSkValid(emfData.skLeft, frameIdx)
			emfSkValRRows[localIdx] = sliceSkValid(emfData.skRight, frameIdx)
		}
		frameIndexValues[localIdx] = int64(localIdx)
	}

	if err := os.Mkdir(outputDir, 0o755); err != nil {
		return nil, err
	}
	metaDir := filepath.Join(outputDir, "meta")
	dataDir := filepath.Join(outputDir, "data", "chunk-000")
	videoDir := filepath.Join(outputDir, "videos", imageKey, "chunk-000")
	videoDirCam0 := filepath.Join(outputDir, "videos", imageKeyCam0, "chunk-000")
	videoDirCam1 := filepath.Join(outputDir, "videos", imageKeyCam1, "chunk-000")
	imageDir := filepath.Join(outputDir, "images", imageKey)
	if err := os.MkdirAll(metaDir, 0o755); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(videoDir, 0o755); err != nil {
		return nil, err
	}
	if cam0Path != "" {
		if err := os.MkdirAll(videoDirCam0, 0o755); err != nil {
			return nil, err
		}
	}
	if cam1Path != "" {
		if err := os.MkdirAll(videoDirCam1, 0o755); err != nil {
			return nil, err
		}
	}
	if err := os.MkdirAll(imageDir, 0o755); err != nil {
		return nil, err
	}
	bundle := WorldPoseBundle{wp: wp}
	if len(opts.StereoFrameMap) > 0 && (cam1Path == "" || len(opts.StereoFrameMap) != numFrames) {
		return nil, fmt.Errorf("stereo frame map requires one entry per pose frame and two source videos")
	}
	videoFrameIndices := func(eye, sourceFrames int) ([]int, error) {
		if len(opts.StereoFrameMap) == 0 {
			return bundle.VideoFrameIndices(inputDir, eye, frameIndices, sourceFrames)
		}
		out := make([]int, len(frameIndices))
		previous := -1
		for i, frame := range frameIndices {
			source := opts.StereoFrameMap[frame][eye]
			if source <= previous || source >= sourceFrames {
				return nil, fmt.Errorf("invalid stereo map: eye %d pose frame %d source frame %d", eye, frame, source)
			}
			out[i], previous = source, source
		}
		return out, nil
	}
	videoIndices, err := videoFrameIndices(0, sourceVideoFrames)
	if err != nil {
		return nil, err
	}
	if err := exportLeRobotVideo(videoPath, filepath.Join(videoDir, "file-000.mp4"), videoIndices, fpsOut); err != nil {
		return nil, err
	}
	if cam0Path != "" {
		if err := exportLeRobotVideo(cam0Path, filepath.Join(videoDirCam0, "file-000.mp4"), videoIndices, fpsOut); err != nil {
			return nil, err
		}
	}
	if cam1Path != "" {
		rightFrames, err := countVideoFrames(cam1Path)
		if err != nil {
			return nil, err
		}
		rightIndices, err := videoFrameIndices(1, rightFrames)
		if err != nil {
			return nil, err
		}
		if err := exportLeRobotVideo(cam1Path, filepath.Join(videoDirCam1, "file-000.mp4"), rightIndices, fpsOut); err != nil {
			return nil, err
		}
	}

	rows := make([]parquetFrameRow, 0, n)
	timestampValues := make([]float32, n)
	for localIdx := range frameIndices {
		timestampValues[localIdx] = float32(float64(localIdx) / float64(fpsOut))
		row := parquetFrameRow{
			ObservationState:     obsStateRows[localIdx],
			Action:               actionRows[localIdx],
			NextReward:           ptrF32(rewardRows[localIdx][0]),
			NextDone:             ptrBool(doneRows[localIdx][0]),
			ObservationJoints:    jointsRows[localIdx],
			ObservationRotmatsL:  rotLeftRows[localIdx],
			ObservationRotmatsR:  rotRightRows[localIdx],
			ObservationHandValid: validRows[localIdx],
			ObservationDetConf:   detRows[localIdx],
			ObservationVisConf:   visRows[localIdx],
			ObservationSlamPose:  slamRows[localIdx],
			ObservationRW2C:      rw2cRows[localIdx],
			ObservationTW2C:      tw2cRows[localIdx],
			ObservationRC2W:      rc2wRows[localIdx],
			ObservationTC2W:      tc2wRows[localIdx],
			ObservationTactileL:  tacLeftRows[localIdx],
			ObservationTactileR:  tacRightRows[localIdx],
			ObservationTactileXL: tacXLeftRows[localIdx],
			ObservationTactileYL: tacYLeftRows[localIdx],
			ObservationTactileXR: tacXRightRows[localIdx],
			ObservationTactileYR: tacYRightRows[localIdx],
			ObservationTacTS:     ptrF64(tacTsRows[localIdx][0]),
			ObservationEgoIMU:    egoIMURows[localIdx],
			Timestamp:            ptrF32(float32(float64(localIdx) / float64(fpsOut))),
			FrameIndex:           ptrI64(int64(localIdx)),
			EpisodeIndex:         ptrI64(0),
			Index:                ptrI64(int64(localIdx)),
			TaskIndex:            ptrI64(0),
		}
		if hasEMF {
			row.ObservationEmfFTPosL = emfFTPosLRows[localIdx]
			row.ObservationEmfFTPosR = emfFTPosRRows[localIdx]
			row.ObservationEmfFTQuatL = emfFTQuatLRows[localIdx]
			row.ObservationEmfFTQuatR = emfFTQuatRRows[localIdx]
			row.ObservationEmfFTValL = emfFTValLRows[localIdx]
			row.ObservationEmfFTValR = emfFTValRRows[localIdx]
			row.ObservationEmfSkPosL = emfSkPosLRows[localIdx]
			row.ObservationEmfSkPosR = emfSkPosRRows[localIdx]
			row.ObservationEmfSkQuatL = emfSkQuatLRows[localIdx]
			row.ObservationEmfSkQuatR = emfSkQuatRRows[localIdx]
			row.ObservationEmfSkValL = emfSkValLRows[localIdx]
			row.ObservationEmfSkValR = emfSkValRRows[localIdx]
		}
		row.PoseExtra = wp.poseExtraRow(frameIndices[localIdx])
		rows = append(rows, row)
	}
	if err := writeDataParquet(filepath.Join(dataDir, "file-000.parquet"), rows, hasEMF, wp); err != nil {
		return nil, err
	}

	if err := saveMetadata(outputDir, inputDir, wp, left, right, segmentInfo, metaData, actionMode, [2]int{start, end}, task, gloveModel, hasEMF); err != nil {
		return nil, err
	}

	featureData := episodeFeatureData{
		obsStateRows:     obsStateRows,
		actionRows:       actionRows,
		rewardRows:       rewardRows,
		doneRows:         doneRows,
		jointsRows:       jointsRows,
		rotLeftRows:      rotLeftRows,
		rotRightRows:     rotRightRows,
		validRows:        validRows,
		detRows:          detRows,
		visRows:          visRows,
		slamRows:         slamRows,
		rw2cRows:         rw2cRows,
		tw2cRows:         tw2cRows,
		rc2wRows:         rc2wRows,
		tc2wRows:         tc2wRows,
		tacLeftRows:      tacLeftRows,
		tacRightRows:     tacRightRows,
		tacXLeftRows:     tacXLeftRows,
		tacYLeftRows:     tacYLeftRows,
		tacXRightRows:    tacXRightRows,
		tacYRightRows:    tacYRightRows,
		tacTsRows:        tacTsRows,
		egoIMURows:       egoIMURows,
		emfFTPosLRows:    emfFTPosLRows,
		emfFTPosRRows:    emfFTPosRRows,
		emfFTQuatLRows:   emfFTQuatLRows,
		emfFTQuatRRows:   emfFTQuatRRows,
		emfFTValLRows:    emfFTValLRows,
		emfFTValRRows:    emfFTValRRows,
		emfSkPosLRows:    emfSkPosLRows,
		emfSkPosRRows:    emfSkPosRRows,
		emfSkQuatLRows:   emfSkQuatLRows,
		emfSkQuatRRows:   emfSkQuatRRows,
		emfSkValLRows:    emfSkValLRows,
		emfSkValRRows:    emfSkValRRows,
		hasEMF:           hasEMF,
		timestampValues:  timestampValues,
		frameIndexValues: frameIndexValues,
	}
	episodeStats, err := computeEpisodeFeatureStats(videoPath, videoIndices, videoInfo.width, videoInfo.height, fpsOut, featureData, opts.ComputeVideoStats)
	if err != nil {
		return nil, err
	}
	if wp.soma15 {
		delete(episodeStats, rotmatsLeftKey)
		delete(episodeStats, rotmatsRightKey)
		delete(episodeStats, handDetConfKey)
		delete(episodeStats, handVisConfKey)
		if err := wp.addPoseStats(episodeStats, frameIndices); err != nil {
			return nil, err
		}
	}
	if err := writeMetaParquets(outputDir, task, n, fpsOut, episodeStats, hasEMF); err != nil {
		return nil, err
	}

	info := map[string]any{
		"codebase_version":       "v3.0",
		"robot_type":             "customized_glove",
		"glove_model":            gloveModel,
		"total_episodes":         1,
		"total_frames":           n,
		"total_tasks":            1,
		"chunks_size":            1000,
		"data_files_size_in_mb":  defaultDataFileSizeInMB,
		"video_files_size_in_mb": defaultVideoFileSizeInMB,
		"fps":                    int(math.Round(videoInfo.fps)),
		"splits": map[string]string{
			"train": "0:1",
		},
		"data_path":  "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
		"video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
	}
	info["features"] = map[string]any{
		imageKey: map[string]any{
			"dtype": "video",
			"shape": []int{3, videoInfo.height, videoInfo.width},
			"names": []string{"channels", "height", "width"},
			"info": map[string]any{
				"video.height":       videoInfo.height,
				"video.width":        videoInfo.width,
				"video.codec":        "h264",
				"video.pix_fmt":      "yuv420p",
				"video.is_depth_map": false,
				"video.fps":          fpsOut,
				"video.channels":     3,
				"has_audio":          false,
			},
		},
		obsStateKey:         map[string]any{"dtype": "float32", "shape": []int{stateDim}, "names": nil},
		actionKey:           map[string]any{"dtype": "float32", "shape": []int{actionDim}, "names": nil},
		rewardKey:           map[string]any{"dtype": "float32", "shape": []int{1}, "names": nil},
		doneKey:             map[string]any{"dtype": "bool", "shape": []int{1}, "names": nil},
		jointsKey:           map[string]any{"dtype": "float32", "shape": []int{jointsDim}, "names": nil},
		rotmatsLeftKey:      map[string]any{"dtype": "float32", "shape": []int{rotDim}, "names": nil},
		rotmatsRightKey:     map[string]any{"dtype": "float32", "shape": []int{rotDim}, "names": nil},
		handValidKey:        map[string]any{"dtype": "bool", "shape": []int{2}, "names": nil},
		handDetConfKey:      map[string]any{"dtype": "float32", "shape": []int{2}, "names": nil},
		handVisConfKey:      map[string]any{"dtype": "float32", "shape": []int{2}, "names": nil},
		slamPoseKey:         map[string]any{"dtype": "float32", "shape": []int{slamDim}, "names": nil},
		rw2cKey:             map[string]any{"dtype": "float32", "shape": []int{rw2cDim}, "names": nil},
		tw2cKey:             map[string]any{"dtype": "float32", "shape": []int{tw2cDim}, "names": nil},
		rc2wKey:             map[string]any{"dtype": "float32", "shape": []int{rc2wDim}, "names": nil},
		tc2wKey:             map[string]any{"dtype": "float32", "shape": []int{tc2wDim}, "names": nil},
		tactileLeftKey:      map[string]any{"dtype": "float32", "shape": []int{len(tacLeftRows[0])}, "names": nil},
		tactileRightKey:     map[string]any{"dtype": "float32", "shape": []int{len(tacRightRows[0])}, "names": nil},
		tactileTFXLeftKey:   map[string]any{"dtype": "float32", "shape": []int{len(tacXLeftRows[0])}, "names": nil},
		tactileTFYLeftKey:   map[string]any{"dtype": "float32", "shape": []int{len(tacYLeftRows[0])}, "names": nil},
		tactileTFXRightKey:  map[string]any{"dtype": "float32", "shape": []int{len(tacXRightRows[0])}, "names": nil},
		tactileTFYRightKey:  map[string]any{"dtype": "float32", "shape": []int{len(tacYRightRows[0])}, "names": nil},
		tactileTimestampKey: map[string]any{"dtype": "float64", "shape": []int{1}, "names": nil},
		egoIMUKey:           map[string]any{"dtype": "float32", "shape": []int{6}, "names": []string{"gx", "gy", "gz", "ax", "ay", "az"}},
		"timestamp":         map[string]any{"dtype": "float32", "shape": []int{1}, "names": nil},
		"frame_index":       map[string]any{"dtype": "int64", "shape": []int{1}, "names": nil},
		"episode_index":     map[string]any{"dtype": "int64", "shape": []int{1}, "names": nil},
		"index":             map[string]any{"dtype": "int64", "shape": []int{1}, "names": nil},
		"task_index":        map[string]any{"dtype": "int64", "shape": []int{1}, "names": nil},
	}
	wp.addPoseFeatures(info["features"].(map[string]any))
	if hasEMF {
		feats := info["features"].(map[string]any)
		feats[emfFTPosLeftKey] = map[string]any{"dtype": "float32", "shape": []int{15}, "names": nil}
		feats[emfFTPosRightKey] = map[string]any{"dtype": "float32", "shape": []int{15}, "names": nil}
		feats[emfFTQuatLeftKey] = map[string]any{"dtype": "float32", "shape": []int{20}, "names": nil}
		feats[emfFTQuatRightKey] = map[string]any{"dtype": "float32", "shape": []int{20}, "names": nil}
		feats[emfFTValidLeftKey] = map[string]any{"dtype": "bool", "shape": []int{5}, "names": nil}
		feats[emfFTValidRightKey] = map[string]any{"dtype": "bool", "shape": []int{5}, "names": nil}
		feats[emfSkPosLeftKey] = map[string]any{"dtype": "float32", "shape": []int{75}, "names": nil}
		feats[emfSkPosRightKey] = map[string]any{"dtype": "float32", "shape": []int{75}, "names": nil}
		feats[emfSkQuatLeftKey] = map[string]any{"dtype": "float32", "shape": []int{100}, "names": nil}
		feats[emfSkQuatRightKey] = map[string]any{"dtype": "float32", "shape": []int{100}, "names": nil}
		feats[emfSkValidLeftKey] = map[string]any{"dtype": "bool", "shape": []int{1}, "names": nil}
		feats[emfSkValidRightKey] = map[string]any{"dtype": "bool", "shape": []int{1}, "names": nil}
	}
	if cam0Path != "" {
		info["features"].(map[string]any)[imageKeyCam0] = map[string]any{
			"dtype": "video",
			"shape": []int{3, videoInfo.height, videoInfo.width},
			"names": []string{"channels", "height", "width"},
		}
	}
	if cam1Path != "" {
		info["features"].(map[string]any)[imageKeyCam1] = map[string]any{
			"dtype": "video",
			"shape": []int{3, videoInfo.height, videoInfo.width},
			"names": []string{"channels", "height", "width"},
		}
	}
	if err := writeJSON(filepath.Join(metaDir, "info.json"), info); err != nil {
		return nil, err
	}
	if err := writeJSON(filepath.Join(metaDir, "stats.json"), featureStatsToJSON(episodeStats)); err != nil {
		return nil, err
	}

	return &ConvertResult{
		OutputDir:   outputDir,
		FrameCount:  n,
		FPS:         int(math.Round(videoInfo.fps)),
		SegmentTask: task,
	}, nil
}

func loadJSONIfExists(path string) map[string]any {
	f, err := os.Open(path)
	if err != nil {
		return map[string]any{}
	}
	defer f.Close()
	out := map[string]any{}
	_ = json.NewDecoder(f).Decode(&out)
	return out
}

func resolveSegmentVideoPaths(inputDir string) (mainPath string, cam0Path string, cam1Path string, err error) {
	cam0 := filepath.Join(inputDir, "video_left_cam0.mp4")
	cam1 := filepath.Join(inputDir, "video_right_cam1.mp4")
	mono := filepath.Join(inputDir, "video.mp4")
	_, err0 := os.Stat(cam0)
	_, err1 := os.Stat(cam1)
	if err0 == nil && err1 == nil {
		return cam0, cam0, cam1, nil
	}
	if _, err := os.Stat(mono); err == nil {
		return mono, "", "", nil
	}
	return "", "", "", fmt.Errorf("missing required video: need stereo pair or video.mp4 in %s", inputDir)
}

func writeJSON(path string, v any) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	// encoding/json rejects NaN/Inf; Pose/SLAM calib and feature stats can contain them.
	return enc.Encode(sanitizeForJSON(v))
}

// sanitizeForJSON replaces NaN/Inf with null so metadata JSON can always be written.
// Arrays of floats become []any so individual bad values can be null without changing valid numbers.
func sanitizeForJSON(v any) any {
	switch x := v.(type) {
	case nil:
		return nil
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil
		}
		return x
	case float32:
		f := float64(x)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil
		}
		return x
	case []float64:
		out := make([]any, len(x))
		for i, f := range x {
			out[i] = sanitizeForJSON(f)
		}
		return out
	case []float32:
		out := make([]any, len(x))
		for i, f := range x {
			out[i] = sanitizeForJSON(f)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, item := range x {
			out[i] = sanitizeForJSON(item)
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, item := range x {
			out[k] = sanitizeForJSON(item)
		}
		return out
	case map[string][]float64:
		out := make(map[string]any, len(x))
		for k, item := range x {
			out[k] = sanitizeForJSON(item)
		}
		return out
	default:
		return v
	}
}

func finiteOr(v, fallback float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return fallback
	}
	return v
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		return err
	}
	return nil
}

type videoProbe struct {
	fps    float64
	width  int
	height int
	frames int
}

func probeVideo(videoPath string) (videoProbe, error) {
	raw, err := exec.Command("ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", videoPath).Output()
	if err != nil {
		return videoProbe{}, err
	}
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return videoProbe{}, err
	}
	streams, _ := payload["streams"].([]any)
	for _, item := range streams {
		stream, ok := item.(map[string]any)
		if !ok {
			continue
		}
		if stream["codec_type"] != "video" {
			continue
		}
		fps := parseFPS(toString(stream["avg_frame_rate"]))
		if fps <= 0 {
			fps = parseFPS(toString(stream["r_frame_rate"]))
		}
		width := int(toFloat(stream["width"]))
		height := int(toFloat(stream["height"]))
		frames := int(toFloat(stream["nb_frames"]))
		return videoProbe{fps: fps, width: width, height: height, frames: frames}, nil
	}
	return videoProbe{}, fmt.Errorf("no video stream in %s", videoPath)
}

func toString(v any) string {
	if s, ok := v.(string); ok {
		return strings.TrimSpace(s)
	}
	return ""
}

func toFloat(v any) float64 {
	switch vv := v.(type) {
	case float64:
		return vv
	case float32:
		return float64(vv)
	case int:
		return float64(vv)
	case int64:
		return float64(vv)
	case string:
		f, _ := strconv.ParseFloat(strings.TrimSpace(vv), 64)
		return f
	default:
		return 0
	}
}

func parseFPS(v string) float64 {
	v = strings.TrimSpace(v)
	if v == "" || v == "0/0" {
		return 0
	}
	if strings.Contains(v, "/") {
		parts := strings.SplitN(v, "/", 2)
		n, _ := strconv.ParseFloat(parts[0], 64)
		d, _ := strconv.ParseFloat(parts[1], 64)
		if d != 0 {
			return n / d
		}
	}
	f, _ := strconv.ParseFloat(v, 64)
	return f
}

// frameCountTolerance matches pose.Client: ffprobe/container indexing can drift by +/-1 (occasionally +/-2).
const frameCountTolerance = 2

// reconcileFrameCounts returns the export length shared by video/pose/tactile.
// Exact equality is preferred; small drifts are capped to the minimum so parquet
// rows never index past any modality.
func reconcileFrameCounts(worldpose, tactileLeft, tactileRight, video int) (int, error) {
	if tactileLeft != tactileRight {
		return 0, fmt.Errorf("frame count mismatch: tactile_left=%d tactile_right=%d", tactileLeft, tactileRight)
	}
	if worldpose <= 0 || tactileLeft <= 0 {
		return 0, fmt.Errorf("invalid frame counts: worldpose=%d tactile=%d", worldpose, tactileLeft)
	}
	if absInt(worldpose-tactileLeft) > frameCountTolerance {
		return 0, fmt.Errorf(
			"frame count mismatch: worldpose=%d tactile_left=%d tactile_right=%d",
			worldpose, tactileLeft, tactileRight,
		)
	}
	numFrames := worldpose
	if tactileLeft < numFrames {
		numFrames = tactileLeft
	}
	if video > 0 {
		if absInt(video-worldpose) > frameCountTolerance {
			return 0, fmt.Errorf("frame count mismatch: video=%d worldpose=%d", video, worldpose)
		}
		if video < numFrames {
			// LeRobot pairs one parquet row with one encoded video frame.
			numFrames = video
		}
	}
	return numFrames, nil
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

func frameRangeFromSegment(numFrames int, fps float64, segmentInfo map[string]any, useTrim bool) (int, int, error) {
	if !useTrim || len(segmentInfo) == 0 {
		return 0, numFrames, nil
	}
	startSec := toFloat(segmentInfo["start"])
	endSec := toFloat(segmentInfo["end"])
	if endSec <= 0 {
		endSec = float64(numFrames) / fps
	}
	start := int(math.Round(startSec * fps))
	end := int(math.Round(endSec * fps))
	if start < 0 {
		start = 0
	}
	if end > numFrames {
		end = numFrames
	}
	if end <= start {
		return 0, 0, fmt.Errorf("invalid segment trim [%d,%d)", start, end)
	}
	return start, end, nil
}

func loadWorldPose(path string) (worldPoseData, error) {
	r, err := npz.Open(path)
	if err != nil {
		return worldPoseData{}, err
	}
	defer r.Close()
	out := worldPoseData{}
	if out.joints, err = readFloatArray(r, "joints", true); err != nil {
		return out, err
	}
	if out.rotmats, err = readFloatArray(r, "rotmats", false); err != nil {
		return out, err
	}
	if len(out.joints.shape) != 4 || out.joints.shape[0] != 2 || out.joints.shape[1] < 1 || out.joints.shape[2] != 21 || out.joints.shape[3] != 3 {
		return out, fmt.Errorf("invalid joints shape: %v", out.joints.shape)
	}
	if err := out.loadSOMA15(r); err != nil {
		return out, err
	}
	if !out.soma15 && len(out.rotmats.data) == 0 {
		return out, fmt.Errorf("missing key rotmats in legacy WorldPose")
	}
	// TachinPoseV2: valid_left / valid_right [T]. V1 glove: pred_valid_detected [2,T].
	if out.valid, err = loadHandValid(r, out.joints); err != nil {
		return out, err
	}
	// V2 no longer writes pred_det_conf / pred_vis_conf; fill 1.0 when absent.
	if out.detConf, err = readFloatArray(r, "pred_det_conf", false); err != nil {
		return out, err
	}
	if len(out.detConf.data) == 0 {
		out.detConf = defaultHandConfFromJoints(out.joints, 1)
	}
	if out.visConf, err = readFloatArray(r, "pred_vis_conf", false); err != nil {
		return out, err
	}
	if len(out.visConf.data) == 0 {
		out.visConf = defaultHandConfFromJoints(out.joints, 1)
	}
	if out.slamTraj, err = readFloatArray(r, "slam_traj", true); err != nil {
		return out, err
	}
	if out.rw2c, err = readFloatArray(r, "R_w2c_sla", true); err != nil {
		return out, err
	}
	if out.tw2c, err = readFloatArray(r, "t_w2c_sla", true); err != nil {
		return out, err
	}
	if out.rc2w, err = readFloatArray(r, "R_c2w_sla", true); err != nil {
		return out, err
	}
	if out.tc2w, err = readFloatArray(r, "t_c2w_sla", true); err != nil {
		return out, err
	}
	if out.soma15 {
		n := out.joints.shape[1]
		for key, arr := range map[string]floatArray{"slam_traj": out.slamTraj, "R_w2c_sla": out.rw2c, "t_w2c_sla": out.tw2c, "R_c2w_sla": out.rc2w, "t_c2w_sla": out.tc2w} {
			tail := []int{3}
			if strings.HasPrefix(key, "R_") {
				tail = []int{3, 3}
			}
			if key == "slam_traj" {
				tail = []int{7}
			}
			want := append([]int{n}, tail...)
			if !slices.Equal(arr.shape, want) {
				return out, fmt.Errorf("invalid %s shape: %v, want %v", key, arr.shape, want)
			}
		}
	}
	out.slamScale = finiteOr(readScalar(r, "slam_scale", 1.0), 1.0)
	out.slamTstamp, _ = readRawNPZArray(r, "slam_tstamp")
	out.slamDisps, _ = readRawNPZArray(r, "slam_disps")

	// Pass through every WorldPose.npz key into worldpose_static.json except
	// per-frame / keyframe arrays already written to parquet or slam_keyframes.npz.
	out.staticCalib = collectWorldPoseStaticCalib(r, out.slamScale)
	if out.soma15 {
		out.staticCalib["sides"] = []string{"left", "right"}
		out.staticCalib["skin_attachment_model"] = SOMAAttachmentModel
		out.staticCalib["skin_attachment_bindings"] = SOMAAttachmentMetadata()
		if err := out.populateAttachmentArrays(); err != nil {
			return out, err
		}
	}
	return out, nil
}

// worldPoseTimeseriesKeys are exported elsewhere (parquet rows or slam_keyframes.npz).
var worldPoseTimeseriesKeys = map[string]struct{}{
	"joints":              {},
	"rotmats":             {},
	"valid_left":          {},
	"valid_right":         {},
	"pred_valid_detected": {},
	"pred_det_conf":       {},
	"pred_vis_conf":       {},
	"slam_traj":           {},
	"R_w2c_sla":           {},
	"t_w2c_sla":           {},
	"R_c2w_sla":           {},
	"t_c2w_sla":           {},
	"slam_tstamp":         {},
	"slam_disps":          {},
	// Per-frame absolute clock (ns); used for tactile align in-pipeline, not static calib.
	"timestamp_ns":  {},
	"timestamps_ns": {}, "valid": {}, "slam_valid": {},
	"joints_rig": {}, "joints_cam0": {}, "joints_world": {},
	"wrist_xf": {}, "T_rig_wrist": {}, "T_cam0_wrist": {}, "T_world_wrist": {},
	"joints25_cam0": {}, "soma_local_rotations": {}, "soma_identity": {}, "soma_scale": {},
	"T_world_body": {}, "T_world_cam0": {},
	"timestamps": {},
}

// collectWorldPoseStaticCalib dumps all remaining WorldPose.npz fields (intrinsics,
// T_cam*_rig, T_imu_cam*, resolution, cam_time_offset_ns, …) into worldpose_static.json.
func collectWorldPoseStaticCalib(r *npz.Reader, slamScale float64) map[string]any {
	out := make(map[string]any)
	seen := make(map[string]struct{})
	for _, entry := range r.Keys() {
		key := strings.TrimSuffix(entry, ".npy")
		if key == "" {
			continue
		}
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		if _, skip := worldPoseTimeseriesKeys[key]; skip {
			continue
		}
		if v, ok := readWorldPoseStaticValue(r, key); ok {
			out[key] = v
		}
	}
	// Prefer the already-normalized scalar used by the rest of the converter.
	out["slam_scale"] = slamScale
	return out
}

func readWorldPoseStaticValue(r *npz.Reader, key string) (any, bool) {
	entry := findEntry(r, key)
	if entry == "" {
		return nil, false
	}
	if hdr := r.Header(entry); hdr != nil && isNPZStringDtype(hdr.Descr.Type) {
		return readStringAny(r, key), true
	}
	v, err := readAnyArray(r, key)
	if err != nil {
		// Last resort: string-like payloads (camera_model etc.).
		if s := readStringAny(r, key); s != "" {
			return s, true
		}
		return nil, false
	}
	return v, true
}

func isNPZStringDtype(descr string) bool {
	d := strings.ToLower(strings.TrimSpace(descr))
	if d == "" {
		return false
	}
	// NumPy string / unicode: '|S…', '<U…', '|O' (object), etc.
	if strings.Contains(d, "u") && (strings.Contains(d, "<u") || strings.Contains(d, ">u") || strings.Contains(d, "|u")) {
		return true
	}
	if strings.Contains(d, "|s") || strings.HasPrefix(d, "s") {
		return true
	}
	if d == "|o" || d == "object" {
		return true
	}
	return false
}

func (wp worldPoseData) jointsDimPerHand() int {
	return flatDim(wp.joints.shape[2:])
}

func defaultHandValidFromJoints(joints floatArray) boolArray {
	hands, frames := 2, 1
	if len(joints.shape) >= 2 {
		hands = joints.shape[0]
		frames = joints.shape[1]
	}
	data := make([]bool, hands*frames)
	for i := range data {
		data[i] = true
	}
	return boolArray{shape: []int{hands, frames}, data: data}
}

// loadHandValid maps WorldPose hand-validity into internal [2,T] boolArray.
// Prefer TachinPoseV2 valid_left/valid_right; fall back to V1 pred_valid_detected;
// if neither exists, mark all frames valid (legacy stereo omit).
func loadHandValid(r *npz.Reader, joints floatArray) (boolArray, error) {
	if findEntry(r, "valid") != "" {
		valid, err := readBoolArray(r, "valid", true)
		if err != nil {
			return boolArray{}, err
		}
		if len(valid.shape) != 2 || valid.shape[0] != 2 || valid.shape[1] != jointsFrameCount(joints) {
			return boolArray{}, fmt.Errorf("invalid valid shape: %v", valid.shape)
		}
		return valid, nil
	}
	left, err := readBoolArray(r, "valid_left", false)
	if err != nil {
		return boolArray{}, err
	}
	right, err := readBoolArray(r, "valid_right", false)
	if err != nil {
		return boolArray{}, err
	}
	if len(left.data) > 0 || len(right.data) > 0 {
		return mergeSideValid(left, right, joints), nil
	}
	legacy, err := readBoolArray(r, "pred_valid_detected", false)
	if err != nil {
		return boolArray{}, err
	}
	if len(legacy.data) > 0 {
		return normalizeHandValidShape(legacy, joints), nil
	}
	return defaultHandValidFromJoints(joints), nil
}

func jointsFrameCount(joints floatArray) int {
	if len(joints.shape) >= 2 && joints.shape[1] > 0 {
		return joints.shape[1]
	}
	return 1
}

func boolSideSeries(arr boolArray, frames int, fill bool) []bool {
	out := make([]bool, frames)
	for i := range out {
		out[i] = fill
	}
	if len(arr.data) == 0 {
		return out
	}
	// Accept [T], [1,T], or flat length T.
	src := arr.data
	n := len(src)
	if n == frames {
		copy(out, src)
		return out
	}
	if len(arr.shape) == 2 && arr.shape[0] == 1 && arr.shape[1] == frames && n >= frames {
		copy(out, src[:frames])
		return out
	}
	copyCount := frames
	if n < copyCount {
		copyCount = n
	}
	copy(out, src[:copyCount])
	return out
}

func mergeSideValid(left, right boolArray, joints floatArray) boolArray {
	frames := jointsFrameCount(joints)
	if n := len(left.data); n > frames {
		frames = n
	}
	if n := len(right.data); n > frames {
		frames = n
	}
	if len(left.shape) == 1 && left.shape[0] > frames {
		frames = left.shape[0]
	}
	if len(right.shape) == 1 && right.shape[0] > frames {
		frames = right.shape[0]
	}
	l := boolSideSeries(left, frames, false)
	r := boolSideSeries(right, frames, false)
	data := make([]bool, 2*frames)
	copy(data[0:frames], l)
	copy(data[frames:2*frames], r)
	return boolArray{shape: []int{2, frames}, data: data}
}

func normalizeHandValidShape(arr boolArray, joints floatArray) boolArray {
	frames := jointsFrameCount(joints)
	if len(arr.shape) == 2 && arr.shape[0] == 2 {
		if arr.shape[1] == frames || frames == 1 {
			return arr
		}
	}
	if len(arr.data) == 2*frames {
		return boolArray{shape: []int{2, frames}, data: append([]bool(nil), arr.data...)}
	}
	// Unexpected layout: keep raw if usable, else all-true.
	if len(arr.data) > 0 && len(arr.shape) == 2 && arr.shape[0] == 2 {
		return arr
	}
	return defaultHandValidFromJoints(joints)
}

func defaultHandConfFromJoints(joints floatArray, fill float32) floatArray {
	hands, frames := 2, 1
	if len(joints.shape) >= 2 {
		hands = joints.shape[0]
		frames = joints.shape[1]
	}
	data := make([]float32, hands*frames)
	for i := range data {
		data[i] = fill
	}
	return floatArray{shape: []int{hands, frames}, data: data}
}

func (wp worldPoseData) rotmatsDimPerHand() int {
	if len(wp.rotmats.shape) < 2 {
		return 0
	}
	return flatDim(wp.rotmats.shape[2:])
}

func handOffset(shape []int, hand, frame int) int {
	frameCount := shape[1]
	dim := flatDim(shape[2:])
	return (hand*frameCount + frame) * dim
}

func flattenHand(arr floatArray, hand, frame int) []float32 {
	if len(arr.shape) < 2 {
		return nil
	}
	dim := flatDim(arr.shape[2:])
	start := handOffset(arr.shape, hand, frame)
	out := make([]float32, dim)
	copy(out, arr.data[start:start+dim])
	return out
}

func flattenFrame(arr floatArray, frame int) []float32 {
	dim := flatDim(arr.shape[1:])
	start := frame * dim
	out := make([]float32, dim)
	copy(out, arr.data[start:start+dim])
	return out
}

func value2D(arr floatArray, i, j int) float32 {
	width := arr.shape[1]
	return arr.data[i*width+j]
}

func isHandValid(arr boolArray, hand, frame int) bool {
	width := arr.shape[1]
	return arr.data[hand*width+frame]
}

func flattenJoints(wp worldPoseData, frame int) []float32 {
	left := flattenHand(wp.joints, 0, frame)
	right := flattenHand(wp.joints, 1, frame)
	if !wp.soma15 && !isHandValid(wp.valid, 0, frame) {
		for i := range left {
			left[i] = 0
		}
	}
	if !wp.soma15 && !isHandValid(wp.valid, 1, frame) {
		for i := range right {
			right[i] = 0
		}
	}
	return append(left, right...)
}

func buildHandState(wp worldPoseData, frame int) []float32 {
	flat := flattenJoints(wp, frame)
	slam := flattenFrame(wp.slamTraj, frame)
	if len(slam) >= 3 {
		slam[0] *= float32(wp.slamScale)
		slam[1] *= float32(wp.slamScale)
		slam[2] *= float32(wp.slamScale)
	}
	return append(flat, slam...)
}

func buildActionVector(wp worldPoseData, frame int, mode string) []float32 {
	current := flattenJoints(wp, frame)
	if mode == "joints" {
		return current
	}
	next := frame + 1
	if next >= wp.joints.shape[1] {
		next = wp.joints.shape[1] - 1
	}
	nxt := flattenJoints(wp, next)
	if mode == "next_joints" {
		return nxt
	}
	out := make([]float32, len(current))
	for i := range current {
		out[i] = nxt[i] - current[i]
	}
	return out
}

func flatDim(shape []int) int {
	d := 1
	for _, s := range shape {
		d *= s
	}
	return d
}

func loadTactile(path string) (tactileData, error) {
	r, err := npz.Open(path)
	if err != nil {
		return tactileData{}, err
	}
	defer r.Close()
	out := tactileData{arrays: map[string]floatArray{}}
	if out.timestamps, err = readTimestamps(r); err != nil {
		return out, err
	}
	for _, key := range r.Keys() {
		base := strings.TrimSuffix(key, ".npy")
		if base == "timestamps" {
			continue
		}
		arr, err := readFloatArrayEntry(r, key)
		if err != nil {
			continue
		}
		out.arrays[base] = arr
	}
	return out, nil
}

func readTimestamps(r *npz.Reader) ([]float64, error) {
	entry := findEntry(r, "timestamps")
	if entry == "" {
		return nil, fmt.Errorf("missing timestamps")
	}
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		return f64, nil
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		out := make([]float64, len(f32))
		for i, v := range f32 {
			out[i] = float64(v)
		}
		return out, nil
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil {
		out := make([]float64, len(i64))
		for i, v := range i64 {
			out[i] = float64(v)
		}
		return out, nil
	}
	return nil, fmt.Errorf("unsupported timestamps type")
}

func flattenTactilePrefix(data tactileData, frameIdx int, prefix string) []float32 {
	var out []float32
	for _, sensorKey := range tactileSensorKeys {
		suffix := strings.SplitN(sensorKey, "_", 2)[1]
		key := prefix + suffix
		arr, ok := data.arrays[key]
		if !ok || len(arr.shape) < 2 {
			continue
		}
		dim := flatDim(arr.shape[1:])
		start := frameIdx * dim
		out = append(out, arr.data[start:start+dim]...)
	}
	if out == nil {
		return []float32{}
	}
	return out
}

func readFloatArray(r *npz.Reader, key string, required bool) (floatArray, error) {
	entry := findEntry(r, key)
	if entry == "" {
		if required {
			return floatArray{}, fmt.Errorf("missing key %s", key)
		}
		return floatArray{}, nil
	}
	return readFloatArrayEntry(r, entry)
}

func readFloatArrayEntry(r *npz.Reader, entry string) (floatArray, error) {
	hdr := r.Header(entry)
	if hdr == nil {
		return floatArray{}, fmt.Errorf("missing header %s", entry)
	}
	shape := append([]int(nil), hdr.Descr.Shape...)
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		return floatArray{shape: shape, data: f32}, nil
	}
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		out := make([]float32, len(f64))
		for i, v := range f64 {
			out[i] = float32(v)
		}
		return floatArray{shape: shape, data: out}, nil
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil {
		out := make([]float32, len(i64))
		for i, v := range i64 {
			out[i] = float32(v)
		}
		return floatArray{shape: shape, data: out}, nil
	}
	return floatArray{}, fmt.Errorf("unsupported dtype: %s", entry)
}

func readBoolArray(r *npz.Reader, key string, required bool) (boolArray, error) {
	entry := findEntry(r, key)
	if entry == "" {
		if required {
			return boolArray{}, fmt.Errorf("missing key %s", key)
		}
		return boolArray{}, nil
	}
	hdr := r.Header(entry)
	shape := append([]int(nil), hdr.Descr.Shape...)
	var b []bool
	if err := r.Read(entry, &b); err == nil {
		return boolArray{shape: shape, data: b}, nil
	}
	// NumPy bool_ is often stored as uint8 / |b1.
	var u8 []uint8
	if err := r.Read(entry, &u8); err == nil {
		out := make([]bool, len(u8))
		for i, v := range u8 {
			out[i] = v != 0
		}
		return boolArray{shape: shape, data: out}, nil
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil {
		out := make([]bool, len(i64))
		for i, v := range i64 {
			out[i] = v != 0
		}
		return boolArray{shape: shape, data: out}, nil
	}
	var i8 []int8
	if err := r.Read(entry, &i8); err == nil {
		out := make([]bool, len(i8))
		for i, v := range i8 {
			out[i] = v != 0
		}
		return boolArray{shape: shape, data: out}, nil
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		out := make([]bool, len(f32))
		for i, v := range f32 {
			out[i] = v != 0
		}
		return boolArray{shape: shape, data: out}, nil
	}
	return boolArray{}, fmt.Errorf("unsupported bool dtype: %s", key)
}

func readScalar(r *npz.Reader, key string, fallback float64) float64 {
	entry := findEntry(r, key)
	if entry == "" {
		return fallback
	}
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil && len(f64) > 0 {
		return f64[0]
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil && len(f32) > 0 {
		return float64(f32[0])
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil && len(i64) > 0 {
		return float64(i64[0])
	}
	return fallback
}

func readAnyOrNil(r *npz.Reader, key string) any {
	v, _ := readAnyArray(r, key)
	return v
}

func readAnyArray(r *npz.Reader, key string) (any, error) {
	entry := findEntry(r, key)
	if entry == "" {
		return nil, fmt.Errorf("missing key %s", key)
	}
	var f64 []float64
	if err := r.Read(entry, &f64); err == nil {
		return f64, nil
	}
	var f32 []float32
	if err := r.Read(entry, &f32); err == nil {
		return f32, nil
	}
	var i64 []int64
	if err := r.Read(entry, &i64); err == nil {
		return i64, nil
	}
	var i32 []int32
	if err := r.Read(entry, &i32); err == nil {
		return i32, nil
	}
	var i16 []int16
	if err := r.Read(entry, &i16); err == nil {
		return i16, nil
	}
	var i8 []int8
	if err := r.Read(entry, &i8); err == nil {
		return i8, nil
	}
	var u64 []uint64
	if err := r.Read(entry, &u64); err == nil {
		return u64, nil
	}
	var u32 []uint32
	if err := r.Read(entry, &u32); err == nil {
		return u32, nil
	}
	var u16 []uint16
	if err := r.Read(entry, &u16); err == nil {
		return u16, nil
	}
	var u8 []uint8
	if err := r.Read(entry, &u8); err == nil {
		return u8, nil
	}
	var b []bool
	if err := r.Read(entry, &b); err == nil {
		return b, nil
	}
	return nil, fmt.Errorf("unsupported key %s", key)
}

func readStringAny(r *npz.Reader, key string) string {
	entry := findEntry(r, key)
	if entry == "" {
		return ""
	}
	var ss []string
	if err := r.Read(entry, &ss); err == nil && len(ss) > 0 {
		return ss[0]
	}
	var raw []byte
	if err := r.Read(entry, &raw); err == nil {
		return string(raw)
	}
	return ""
}

func findEntry(r *npz.Reader, key string) string {
	want := key + ".npy"
	for _, k := range r.Keys() {
		if k == key || k == want || strings.TrimSuffix(k, ".npy") == key {
			return k
		}
	}
	return ""
}

func saveMetadata(
	outputDir, inputDir string,
	wp worldPoseData,
	left tactileData,
	right tactileData,
	segmentInfo map[string]any,
	metaData map[string]any,
	actionMode string,
	frameRange [2]int,
	task string,
	gloveModel string,
	hasEMF bool,
) error {
	metaDir := filepath.Join(outputDir, "meta")
	if err := os.MkdirAll(metaDir, 0o755); err != nil {
		return err
	}
	if wp.soma15 {
		if calibration := structuredCalibration(wp.staticCalib, inputDir); calibration != nil {
			wp.staticCalib["flash_candidate"] = calibration
		}
	}
	if err := writeJSON(filepath.Join(metaDir, "worldpose_static.json"), wp.staticCalib); err != nil {
		return err
	}
	slamTstamp, err := rawNPZToWriteValue(wp.slamTstamp)
	if err != nil {
		slamTstamp = emptyRawNPZWriteValue(rawNPZInt32)
	}
	slamDisps, err := rawNPZToWriteValue(wp.slamDisps)
	if err != nil {
		slamDisps = emptyRawNPZWriteValue(rawNPZFloat32)
	}
	if err := npz.Write(filepath.Join(metaDir, "slam_keyframes.npz"), map[string]any{
		"slam_tstamp": slamTstamp,
		"slam_disps":  slamDisps,
	}); err != nil {
		return err
	}
	layout := map[string]any{
		"sensor_keys": tactileSensorKeys,
		"left":        tactileSensorLayout(left),
		"right":       tactileSensorLayout(right),
		"flat_dims": map[string]int{
			"tactile":      len(flattenTactilePrefix(left, 0, "tactile_")),
			"tf_tactile_x": len(flattenTactilePrefix(left, 0, "tf_tactile_x_")),
			"tf_tactile_y": len(flattenTactilePrefix(left, 0, "tf_tactile_y_")),
		},
	}
	if err := writeJSON(filepath.Join(metaDir, "tactile_layout.json"), layout); err != nil {
		return err
	}
	episodeAssets := []string{
		"meta/worldpose_static.json",
		"meta/slam_keyframes.npz",
		"meta/tactile_layout.json",
		"meta/ego_imu.csv",
		"meta/tactile_raw_left.npz",
		"meta/tactile_raw_right.npz",
	}
	perFrame := []string{
		tactileLeftKey, tactileRightKey, tactileTFXLeftKey, tactileTFYLeftKey, tactileTFXRightKey, tactileTFYRightKey, tactileTimestampKey,
		egoIMUKey,
	}
	if hasEMF {
		perFrame = append(perFrame,
			emfFTPosLeftKey, emfFTPosRightKey, emfFTQuatLeftKey, emfFTQuatRightKey, emfFTValidLeftKey, emfFTValidRightKey,
			emfSkPosLeftKey, emfSkPosRightKey, emfSkQuatLeftKey, emfSkQuatRightKey, emfSkValidLeftKey, emfSkValidRightKey,
		)
		episodeAssets = append(episodeAssets,
			"meta/emf_layout.json",
			"meta/emf_fingertips_left_raw.npz",
			"meta/emf_fingertips_right_raw.npz",
			"meta/emf_skeleton_left_raw.npz",
			"meta/emf_skeleton_right_raw.npz",
		)
	}
	sidecar := map[string]any{
		"source_dir":   inputDir,
		"segment_info": segmentInfo,
		"meta_data":    metaData,
		"action_mode":  actionMode,
		"glove_model":  gloveModel,
		"frame_range":  []int{frameRange[0], frameRange[1]},
		"task_used":    task,
		"raw_feature_keys": map[string]any{
			"video": imageKey,
			"worldpose_per_frame": []string{
				jointsKey, rotmatsLeftKey, rotmatsRightKey, handValidKey, handDetConfKey, handVisConfKey,
				slamPoseKey, rw2cKey, tw2cKey, rc2wKey, tc2wKey,
			},
			"tactile_per_frame": perFrame,
			"episode_assets":    episodeAssets,
		},
	}
	rawKeys := sidecar["raw_feature_keys"].(map[string]any)
	if wp.soma15 {
		keys := []string{jointsKey, handValidKey, slamPoseKey, rw2cKey, tw2cKey, rc2wKey, tc2wKey, "observation.slam_valid", "observation.timestamp_ns"}
		for key := range wp.extraFloats {
			keys = append(keys, "observation."+key)
		}
		rawKeys["worldpose_per_frame"] = keys
		sidecar["pose_schema"] = soma15Schema
		sidecar["missing_policy"] = "NaN + hand_valid; world requires hand_valid & slam_valid"
		sidecar["skin_attachment_model"] = SOMAAttachmentModel
		sidecar["slam_aliases"] = "R_c2w/t_c2w are body-to-world, not cam0-to-world"
		sidecar["stats_missing_policy"] = "ignore nonfinite samples per component; count is per component"
	}
	rawKeys["episode_assets"] = append(episodeAssets, "meta/WorldPose.npz", "meta/infer_meta.json")
	if err := writeJSON(filepath.Join(metaDir, "source_export.json"), sidecar); err != nil {
		return err
	}
	if err := copyFile(filepath.Join(inputDir, "WorldPose.npz"), filepath.Join(metaDir, "WorldPose.npz")); err != nil {
		return err
	}
	if _, err := os.Stat(filepath.Join(inputDir, "infer_meta.json")); err == nil {
		if err := copyFile(filepath.Join(inputDir, "infer_meta.json"), filepath.Join(metaDir, "infer_meta.json")); err != nil {
			return err
		}
	} else if wp.soma15 {
		return err
	}
	for _, name := range []string{"meta_data.json", "segment_info.json"} {
		copySidecarIfExists(inputDir, metaDir, name)
	}
	for _, name := range []string{"video_left_ts.csv", "video_right_ts.csv", "ego_imu.csv", "tactile_raw_left.npz", "tactile_raw_right.npz"} {
		copySidecarIfExists(inputDir, metaDir, name)
	}
	if hasEMF {
		for _, name := range []string{
			"emf_layout.json",
			"emf_fingertips_left_raw.npz", "emf_fingertips_right_raw.npz",
			"emf_skeleton_left_raw.npz", "emf_skeleton_right_raw.npz",
		} {
			copySidecarIfExists(inputDir, metaDir, name)
		}
	}
	return nil
}

func tactileSensorLayout(data tactileData) map[string][2]int {
	out := map[string][2]int{}
	for _, key := range tactileSensorKeys {
		arr, ok := data.arrays[key]
		if !ok || len(arr.shape) < 3 {
			continue
		}
		out[key] = [2]int{arr.shape[1], arr.shape[2]}
	}
	return out
}

func rewriteParquetWithSchema(path string, schema *parquet.Schema) error {
	src, err := os.Open(path)
	if err != nil {
		return err
	}
	defer src.Close()

	tmpPath := path + ".tmp"
	dst, err := os.Create(tmpPath)
	if err != nil {
		return err
	}

	reader := parquet.NewReader(src)
	writer := parquet.NewWriter(dst, schema)
	_, err = parquet.CopyRows(writer, reader)
	closeErr := writer.Close()
	fileCloseErr := dst.Close()
	if err == nil {
		err = closeErr
	}
	if err == nil {
		err = fileCloseErr
	}
	if err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return os.Rename(tmpPath, path)
}

func buildDataParquetSchema(hasEMF bool) *parquet.Schema {
	g := parquet.Group{
		obsStateKey:         optionalFloatListNode(),
		actionKey:           optionalFloatListNode(),
		rewardKey:           parquet.Optional(parquet.Leaf(parquet.FloatType)),
		doneKey:             parquet.Optional(parquet.Leaf(parquet.BooleanType)),
		jointsKey:           optionalFloatListNode(),
		rotmatsLeftKey:      optionalFloatListNode(),
		rotmatsRightKey:     optionalFloatListNode(),
		handValidKey:        optionalBoolListNode(),
		handDetConfKey:      optionalFloatListNode(),
		handVisConfKey:      optionalFloatListNode(),
		slamPoseKey:         optionalFloatListNode(),
		rw2cKey:             optionalFloatListNode(),
		tw2cKey:             optionalFloatListNode(),
		rc2wKey:             optionalFloatListNode(),
		tc2wKey:             optionalFloatListNode(),
		tactileLeftKey:      optionalFloatListNode(),
		tactileRightKey:     optionalFloatListNode(),
		tactileTFXLeftKey:   optionalFloatListNode(),
		tactileTFYLeftKey:   optionalFloatListNode(),
		tactileTFXRightKey:  optionalFloatListNode(),
		tactileTFYRightKey:  optionalFloatListNode(),
		tactileTimestampKey: parquet.Optional(parquet.Leaf(parquet.DoubleType)),
		egoIMUKey:           optionalFloatListNode(),
		"timestamp":         parquet.Optional(parquet.Leaf(parquet.FloatType)),
		"frame_index":       parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"episode_index":     parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"index":             parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"task_index":        parquet.Optional(parquet.Leaf(parquet.Int64Type)),
	}
	if hasEMF {
		g[emfFTPosLeftKey] = optionalFloatListNode()
		g[emfFTPosRightKey] = optionalFloatListNode()
		g[emfFTQuatLeftKey] = optionalFloatListNode()
		g[emfFTQuatRightKey] = optionalFloatListNode()
		g[emfFTValidLeftKey] = optionalBoolListNode()
		g[emfFTValidRightKey] = optionalBoolListNode()
		g[emfSkPosLeftKey] = optionalFloatListNode()
		g[emfSkPosRightKey] = optionalFloatListNode()
		g[emfSkQuatLeftKey] = optionalFloatListNode()
		g[emfSkQuatRightKey] = optionalFloatListNode()
		g[emfSkValidLeftKey] = optionalBoolListNode()
		g[emfSkValidRightKey] = optionalBoolListNode()
	}
	return parquet.NewSchema("schema", g)
}

func buildTasksParquetSchema() *parquet.Schema {
	return parquet.NewSchema("schema", parquet.Group{
		"task_index":        parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"__index_level_0__": parquet.Optional(parquet.String()),
	})
}

func buildEpisodesParquetSchema(hasEMF bool) *parquet.Schema {
	g := parquet.Group{
		"episode_index":      parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"tasks":              optionalStringListNode(),
		"length":             parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"data/chunk_index":   parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"data/file_index":    parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"dataset_from_index": parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"dataset_to_index":   parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"videos/observation.images.main/chunk_index":    parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"videos/observation.images.main/file_index":     parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"videos/observation.images.main/from_timestamp": parquet.Optional(parquet.Leaf(parquet.DoubleType)),
		"videos/observation.images.main/to_timestamp":   parquet.Optional(parquet.Leaf(parquet.DoubleType)),
		"meta/episodes/chunk_index":                     parquet.Optional(parquet.Leaf(parquet.Int64Type)),
		"meta/episodes/file_index":                      parquet.Optional(parquet.Leaf(parquet.Int64Type)),
	}

	statFeatures := []string{
		imageKey, obsStateKey, actionKey, rewardKey, doneKey,
		jointsKey, rotmatsLeftKey, rotmatsRightKey, handValidKey, handDetConfKey, handVisConfKey,
		slamPoseKey, rw2cKey, tw2cKey, rc2wKey, tc2wKey,
		tactileLeftKey, tactileRightKey, tactileTFXLeftKey, tactileTFYLeftKey, tactileTFXRightKey, tactileTFYRightKey,
		tactileTimestampKey, egoIMUKey, "timestamp", "frame_index", "episode_index", "index", "task_index",
	}
	// EMF stats columns are added by buildEpisodesParquetSchema(hasEMF).
	for _, feature := range statFeatures {
		if feature == imageKey {
			g["stats/"+feature+"/min"] = optionalTripleDoubleListNode()
			g["stats/"+feature+"/max"] = optionalTripleDoubleListNode()
			g["stats/"+feature+"/mean"] = optionalTripleDoubleListNode()
			g["stats/"+feature+"/std"] = optionalTripleDoubleListNode()
			g["stats/"+feature+"/count"] = optionalIntListNode()
			g["stats/"+feature+"/q01"] = optionalTripleDoubleListNode()
			g["stats/"+feature+"/q10"] = optionalTripleDoubleListNode()
			g["stats/"+feature+"/q50"] = optionalTripleDoubleListNode()
			g["stats/"+feature+"/q90"] = optionalTripleDoubleListNode()
			g["stats/"+feature+"/q99"] = optionalTripleDoubleListNode()
			continue
		}
		isBool := feature == doneKey || feature == handValidKey ||
			feature == emfFTValidLeftKey || feature == emfFTValidRightKey ||
			feature == emfSkValidLeftKey || feature == emfSkValidRightKey
		isInt := feature == "frame_index" || feature == "episode_index" || feature == "index" || feature == "task_index"
		if isBool {
			g["stats/"+feature+"/min"] = optionalBoolListNode()
			g["stats/"+feature+"/max"] = optionalBoolListNode()
		} else if isInt {
			g["stats/"+feature+"/min"] = optionalIntListNode()
			g["stats/"+feature+"/max"] = optionalIntListNode()
		} else {
			g["stats/"+feature+"/min"] = optionalDoubleListNode()
			g["stats/"+feature+"/max"] = optionalDoubleListNode()
		}
		g["stats/"+feature+"/mean"] = optionalDoubleListNode()
		g["stats/"+feature+"/std"] = optionalDoubleListNode()
		g["stats/"+feature+"/count"] = optionalIntListNode()
		g["stats/"+feature+"/q01"] = optionalDoubleListNode()
		g["stats/"+feature+"/q10"] = optionalDoubleListNode()
		g["stats/"+feature+"/q50"] = optionalDoubleListNode()
		g["stats/"+feature+"/q90"] = optionalDoubleListNode()
		g["stats/"+feature+"/q99"] = optionalDoubleListNode()
	}
	if hasEMF {
		emfFeatures := []string{
			emfFTPosLeftKey, emfFTPosRightKey, emfFTQuatLeftKey, emfFTQuatRightKey,
			emfFTValidLeftKey, emfFTValidRightKey,
			emfSkPosLeftKey, emfSkPosRightKey, emfSkQuatLeftKey, emfSkQuatRightKey,
			emfSkValidLeftKey, emfSkValidRightKey,
		}
		for _, feature := range emfFeatures {
			isBool := feature == emfFTValidLeftKey || feature == emfFTValidRightKey ||
				feature == emfSkValidLeftKey || feature == emfSkValidRightKey
			if isBool {
				g["stats/"+feature+"/min"] = optionalBoolListNode()
				g["stats/"+feature+"/max"] = optionalBoolListNode()
			} else {
				g["stats/"+feature+"/min"] = optionalDoubleListNode()
				g["stats/"+feature+"/max"] = optionalDoubleListNode()
			}
			g["stats/"+feature+"/mean"] = optionalDoubleListNode()
			g["stats/"+feature+"/std"] = optionalDoubleListNode()
			g["stats/"+feature+"/count"] = optionalIntListNode()
			g["stats/"+feature+"/q01"] = optionalDoubleListNode()
			g["stats/"+feature+"/q10"] = optionalDoubleListNode()
			g["stats/"+feature+"/q50"] = optionalDoubleListNode()
			g["stats/"+feature+"/q90"] = optionalDoubleListNode()
			g["stats/"+feature+"/q99"] = optionalDoubleListNode()
		}
	}
	return parquet.NewSchema("schema", g)
}

func optionalFloatListNode() parquet.Node {
	return parquet.Optional(parquet.List(parquet.Optional(parquet.Leaf(parquet.FloatType))))
}

func optionalBoolListNode() parquet.Node {
	return parquet.Optional(parquet.List(parquet.Optional(parquet.Leaf(parquet.BooleanType))))
}

func optionalStringListNode() parquet.Node {
	return parquet.Optional(parquet.List(parquet.Optional(parquet.String())))
}

func optionalDoubleListNode() parquet.Node {
	return parquet.Optional(parquet.List(parquet.Optional(parquet.Leaf(parquet.DoubleType))))
}

func optionalIntListNode() parquet.Node {
	return parquet.Optional(parquet.List(parquet.Optional(parquet.Leaf(parquet.Int64Type))))
}

func optionalTripleDoubleListNode() parquet.Node {
	return parquet.Optional(
		parquet.List(
			parquet.Optional(
				parquet.List(
					parquet.Optional(
						parquet.List(
							parquet.Optional(parquet.Leaf(parquet.DoubleType)),
						),
					),
				),
			),
		),
	)
}

func ptrI64(v int64) *int64     { return &v }
func ptrF64(v float64) *float64 { return &v }
func ptrF32(v float32) *float32 { return &v }
func ptrBool(v bool) *bool      { return &v }
func ptrStr(v string) *string   { return &v }

func float32PtrSlice(vals []float32) []*float32 {
	out := make([]*float32, len(vals))
	for i, v := range vals {
		x := v
		out[i] = &x
	}
	return out
}

func boolPtrSlice(vals []bool) []*bool {
	out := make([]*bool, len(vals))
	for i, v := range vals {
		x := v
		out[i] = &x
	}
	return out
}

func frameRowToParquetMap(row parquetFrameRow, hasEMF bool) map[string]any {
	m := map[string]any{
		obsStateKey:         float32PtrSlice(row.ObservationState),
		actionKey:           float32PtrSlice(row.Action),
		rewardKey:           row.NextReward,
		doneKey:             row.NextDone,
		jointsKey:           float32PtrSlice(row.ObservationJoints),
		rotmatsLeftKey:      float32PtrSlice(row.ObservationRotmatsL),
		rotmatsRightKey:     float32PtrSlice(row.ObservationRotmatsR),
		handValidKey:        boolPtrSlice(row.ObservationHandValid),
		handDetConfKey:      float32PtrSlice(row.ObservationDetConf),
		handVisConfKey:      float32PtrSlice(row.ObservationVisConf),
		slamPoseKey:         float32PtrSlice(row.ObservationSlamPose),
		rw2cKey:             float32PtrSlice(row.ObservationRW2C),
		tw2cKey:             float32PtrSlice(row.ObservationTW2C),
		rc2wKey:             float32PtrSlice(row.ObservationRC2W),
		tc2wKey:             float32PtrSlice(row.ObservationTC2W),
		tactileLeftKey:      float32PtrSlice(row.ObservationTactileL),
		tactileRightKey:     float32PtrSlice(row.ObservationTactileR),
		tactileTFXLeftKey:   float32PtrSlice(row.ObservationTactileXL),
		tactileTFYLeftKey:   float32PtrSlice(row.ObservationTactileYL),
		tactileTFXRightKey:  float32PtrSlice(row.ObservationTactileXR),
		tactileTFYRightKey:  float32PtrSlice(row.ObservationTactileYR),
		tactileTimestampKey: row.ObservationTacTS,
		egoIMUKey:           float32PtrSlice(row.ObservationEgoIMU),
		"timestamp":         row.Timestamp,
		"frame_index":       row.FrameIndex,
		"episode_index":     row.EpisodeIndex,
		"index":             row.Index,
		"task_index":        row.TaskIndex,
	}
	if hasEMF {
		m[emfFTPosLeftKey] = float32PtrSlice(row.ObservationEmfFTPosL)
		m[emfFTPosRightKey] = float32PtrSlice(row.ObservationEmfFTPosR)
		m[emfFTQuatLeftKey] = float32PtrSlice(row.ObservationEmfFTQuatL)
		m[emfFTQuatRightKey] = float32PtrSlice(row.ObservationEmfFTQuatR)
		m[emfFTValidLeftKey] = boolPtrSlice(row.ObservationEmfFTValL)
		m[emfFTValidRightKey] = boolPtrSlice(row.ObservationEmfFTValR)
		m[emfSkPosLeftKey] = float32PtrSlice(row.ObservationEmfSkPosL)
		m[emfSkPosRightKey] = float32PtrSlice(row.ObservationEmfSkPosR)
		m[emfSkQuatLeftKey] = float32PtrSlice(row.ObservationEmfSkQuatL)
		m[emfSkQuatRightKey] = float32PtrSlice(row.ObservationEmfSkQuatR)
		m[emfSkValidLeftKey] = boolPtrSlice(row.ObservationEmfSkValL)
		m[emfSkValidRightKey] = boolPtrSlice(row.ObservationEmfSkValR)
	}
	return m
}

func writeDataParquet(path string, rows []parquetFrameRow, hasEMF bool, poseData ...worldPoseData) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	schema := buildDataParquetSchema(hasEMF)
	if len(poseData) > 0 && poseData[0].soma15 {
		schema = poseData[0].poseParquetSchema(schema)
	}
	writer := parquet.NewGenericWriter[any](f, schema)
	parquetRows := make([]any, len(rows))
	for i, row := range rows {
		m := frameRowToParquetMap(row, hasEMF)
		if len(poseData) > 0 && poseData[0].soma15 {
			delete(m, rotmatsLeftKey)
			delete(m, rotmatsRightKey)
			delete(m, handDetConfKey)
			delete(m, handVisConfKey)
		}
		for k, v := range row.PoseExtra {
			m[k] = v
		}
		parquetRows[i] = m
	}
	if _, err := writer.Write(parquetRows); err != nil {
		_ = writer.Close()
		_ = f.Close()
		return err
	}
	if err := writer.Close(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func writeMetaParquets(outputDir, task string, frameCount, fps int, episodeStats map[string]FeatureStats, hasEMF bool) error {
	metaDir := filepath.Join(outputDir, "meta")
	taskRows := []parquetTaskRow{
		{TaskIndex: ptrI64(0), Index: ptrStr(task)},
	}
	tasksPath := filepath.Join(metaDir, "tasks.parquet")
	if err := parquet.WriteFile(tasksPath, taskRows); err != nil {
		return err
	}
	if err := rewriteParquetWithSchema(tasksPath, buildTasksParquetSchema()); err != nil {
		return err
	}
	episodesDir := filepath.Join(metaDir, "episodes", "chunk-000")
	if err := os.MkdirAll(episodesDir, 0o755); err != nil {
		return err
	}
	seconds := 0.0
	if fps > 0 {
		seconds = float64(frameCount) / float64(fps)
	}
	row := map[string]any{
		"episode_index":      ptrI64(0),
		"tasks":              []string{task},
		"length":             ptrI64(int64(frameCount)),
		"data/chunk_index":   ptrI64(0),
		"data/file_index":    ptrI64(0),
		"dataset_from_index": ptrI64(0),
		"dataset_to_index":   ptrI64(int64(frameCount)),
		"videos/observation.images.main/chunk_index":    ptrI64(0),
		"videos/observation.images.main/file_index":     ptrI64(0),
		"videos/observation.images.main/from_timestamp": ptrF64(0),
		"videos/observation.images.main/to_timestamp":   ptrF64(seconds),
		"meta/episodes/chunk_index":                     ptrI64(0),
		"meta/episodes/file_index":                      ptrI64(0),
	}
	for k, v := range episodeStatsToParquetRow(episodeStats) {
		row[k] = v
	}
	episodesPath := filepath.Join(episodesDir, "file-000.parquet")
	return writeEpisodesParquet(episodesPath, row, hasEMF)
}

func writeEpisodesParquet(path string, row map[string]any, hasEMF bool) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	schema := buildEpisodesParquetSchema(hasEMF)
	group := parquet.Group{}
	for _, field := range schema.Fields() {
		if _, ok := row[field.Name()]; ok {
			group[field.Name()] = field
		}
	}
	for key, value := range row {
		if _, ok := group[key]; !ok {
			group[key] = poseValueNode(value)
		}
	}
	schema = parquet.NewSchema("schema", group)
	writer := parquet.NewGenericWriter[any](f, schema)
	if _, err := writer.Write([]any{row}); err != nil {
		_ = writer.Close()
		_ = f.Close()
		return err
	}
	if err := writer.Close(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}
