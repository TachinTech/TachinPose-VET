package emf

import (
	"encoding/json"
	"os"
)

type metaPoseSide struct {
	InvalidEvents []struct {
		Start  float64 `json:"start"`
		End    float64 `json:"end"`
		Resume float64 `json:"resume"`
		Reason string  `json:"reason"`
	} `json:"invalid_events"`
	Snapshot map[string]any `json:"snapshot"`
}

type metaDataPose struct {
	Pose map[string]metaPoseSide `json:"pose"`
	Emf  map[string]any          `json:"emf"`
}

// LoadInvalidEvents reads pose.{side}.invalid_events from meta_data.json.
func LoadInvalidEvents(metaPath, side string) ([]InvalidEvent, error) {
	b, err := os.ReadFile(metaPath)
	if err != nil {
		return nil, err
	}
	var md metaDataPose
	if err := json.Unmarshal(b, &md); err != nil {
		return nil, err
	}
	ps, ok := md.Pose[side]
	if !ok {
		return nil, nil
	}
	out := make([]InvalidEvent, 0, len(ps.InvalidEvents))
	for _, e := range ps.InvalidEvents {
		out = append(out, InvalidEvent{
			Start:  e.Start,
			End:    e.End,
			Resume: e.Resume,
			Reason: e.Reason,
		})
	}
	return out, nil
}

// BuildLayoutJSON builds meta/emf_layout.json content from meta_data + npz metadata.
func BuildLayoutJSON(metaPath string, leftFT, rightFT *Fingertips, leftSk, rightSk *Skeleton) (map[string]any, error) {
	b, err := os.ReadFile(metaPath)
	if err != nil {
		return nil, err
	}
	var raw map[string]any
	if err := json.Unmarshal(b, &raw); err != nil {
		return nil, err
	}
	pose, _ := raw["pose"].(map[string]any)
	layout := map[string]any{
		"schema": "emf_layout.v1",
		"fingertips": map[string]any{
			"finger_names":     []string{"thumb", "index", "middle", "ring", "pinky"},
			"position_unit":    "m",
			"quaternion_order": "xyzw",
			"coordinate_frame": "emf_reference",
			"shape_pos":        []int{5, 3},
			"shape_quat":       []int{5, 4},
		},
		"skeleton": map[string]any{
			"node_count":       numSkeletonNodes,
			"position_unit":    "m",
			"quaternion_order": "xyzw",
			"coordinate_frame": "wrist_local",
			"shape_pos":        []int{25, 3},
			"shape_quat":       []int{25, 4},
		},
		"pose_snapshot": pose,
	}
	if leftFT != nil && leftFT.MetadataJSON != "" {
		var m map[string]any
		if json.Unmarshal([]byte(leftFT.MetadataJSON), &m) == nil {
			layout["fingertips_left_meta"] = m
		}
	}
	if rightFT != nil && rightFT.MetadataJSON != "" {
		var m map[string]any
		if json.Unmarshal([]byte(rightFT.MetadataJSON), &m) == nil {
			layout["fingertips_right_meta"] = m
		}
	}
	if leftSk != nil && leftSk.MetadataJSON != "" {
		var m map[string]any
		if json.Unmarshal([]byte(leftSk.MetadataJSON), &m) == nil {
			if names, ok := m["node_names"]; ok {
				layout["skeleton"].(map[string]any)["node_names"] = names
			}
			layout["skeleton_left_meta"] = m
		}
	}
	if rightSk != nil && rightSk.MetadataJSON != "" {
		var m map[string]any
		if json.Unmarshal([]byte(rightSk.MetadataJSON), &m) == nil {
			layout["skeleton_right_meta"] = m
		}
	}
	_ = pose // optional; snapshot omitted when meta lacks pose
	return layout, nil
}
