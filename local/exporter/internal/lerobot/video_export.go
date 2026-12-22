package lerobot

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// exportLeRobotVideo re-encodes the selected frame range into a CFR H.264 mp4 whose
// presentation timestamps start at 0 and advance by 1/fps. Raw segment videos often
// have first-frame DTS/PTS offsets (~1/fps) that break LeRobot's strict decode
// tolerance when parquet timestamps use frame_index/fps from zero.
func exportLeRobotVideo(srcPath, dstPath string, frameIndices []int, fps int) error {
	if len(frameIndices) == 0 {
		return fmt.Errorf("no frames to export video")
	}
	if fps <= 0 {
		return fmt.Errorf("invalid fps: %d", fps)
	}
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
		return err
	}

	filter := VideoSelectionFilter(frameIndices, fps)

	run := func(syncFlag string) (string, error) {
		cmd := exec.Command(
			"ffmpeg",
			"-hide_banner", "-loglevel", "error", "-y",
			"-i", srcPath,
			"-an",
			"-vf", filter,
			"-r", strconv.Itoa(fps), syncFlag, "cfr",
			"-c:v", "libx264",
			"-pix_fmt", "yuv420p",
			"-bf", "0",
			"-preset", "ultrafast",
			"-movflags", "+faststart",
			dstPath,
		)
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		err := cmd.Run()
		return strings.TrimSpace(stderr.String()), err
	}
	stderr, err := run("-fps_mode")
	if err != nil && strings.Contains(stderr, "Unrecognized option 'fps_mode'") {
		// The TachinPose 1.5.1 runtime ships with FFmpeg 4, where CFR is a global option.
		stderr, err = run("-vsync")
	}
	if err != nil {
		return fmt.Errorf("ffmpeg export video: %w: %s", err, stderr)
	}
	return verifyExportedVideoFrames(dstPath, len(frameIndices))
}

// countVideoFrames returns the number of decodable video frames (reads the full stream).
func countVideoFrames(videoPath string) (int, error) {
	cmd := exec.Command(
		"ffprobe",
		"-v", "error",
		"-select_streams", "v:0",
		"-count_frames",
		"-show_entries", "stream=nb_read_frames",
		"-of", "default=nokey=1:noprint_wrappers=1",
		videoPath,
	)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return 0, fmt.Errorf("ffprobe count frames: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	n, err := strconv.Atoi(strings.TrimSpace(string(out)))
	if err != nil || n <= 0 {
		return 0, fmt.Errorf("ffprobe count frames: invalid count %q", strings.TrimSpace(string(out)))
	}
	return n, nil
}

func verifyExportedVideoFrames(videoPath string, expected int) error {
	if expected <= 0 {
		return fmt.Errorf("invalid expected frame count: %d", expected)
	}
	got, err := countVideoFrames(videoPath)
	if err != nil {
		return err
	}
	if got != expected {
		return fmt.Errorf("exported video has %d frames, expected %d (parquet rows)", got, expected)
	}
	return nil
}
