package lerobot

// WorldPoseBundle exposes pose arrays from WorldPose.npz.
type WorldPoseBundle struct {
	wp worldPoseData
}

// FrameCount returns the number of frames in the joints array.
func (w WorldPoseBundle) FrameCount() int {
	if len(w.wp.joints.shape) < 2 {
		return 0
	}
	return w.wp.joints.shape[1]
}

// HandValid reports whether a hand is valid at frame.
func (w WorldPoseBundle) HandValid(hand, frame int) bool {
	return isHandValid(w.wp.valid, hand, frame)
}

// HasRotmats reports whether WorldPose includes enough rotmat data for glove attach.
func (w WorldPoseBundle) HasRotmats() bool {
	return w.wp.rotmatsDimPerHand() >= RotmatCount*9
}

// Rotmats returns 16 row-major 3x3 rotation matrices for one hand at frame (rig frame).
func (w WorldPoseBundle) Rotmats(hand, frame int) [RotmatCount][3][3]float32 {
	var out [RotmatCount][3][3]float32
	if !w.HasRotmats() {
		return out
	}
	flat := flattenHand(w.wp.rotmats, hand, frame)
	for i := 0; i < RotmatCount; i++ {
		base := i * 9
		if base+8 >= len(flat) {
			break
		}
		for r := 0; r < 3; r++ {
			for c := 0; c < 3; c++ {
				out[i][r][c] = flat[base+r*3+c]
			}
		}
	}
	return out
}

// StaticCalib returns camera calibration metadata from WorldPose.npz.
func (w WorldPoseBundle) StaticCalib() map[string]any {
	return w.wp.staticCalib
}

const RotmatCount = 16
