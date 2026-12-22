// Command lerobot-local aligns local recorder streams and exports a LeRobot episode.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"

	"codeberg.org/sbinet/npyio/npz"
	"github.com/TachinTech/TachinPose-VET/local/exporter/internal/emf"
	"github.com/TachinTech/TachinPose-VET/local/exporter/internal/lerobot"
	"github.com/TachinTech/TachinPose-VET/local/exporter/internal/tactile"
)

func main() {
	input := flag.String("input", "", "writable segment staging directory")
	output := flag.String("output", "", "new LeRobot directory")
	task := flag.String("task", "", "task label for the episode")
	pairs := flag.String("pairs", "", "JSON of [cam0_index, cam1_index, timestamp_ns] triples")
	flag.Parse()
	if *input == "" || *output == "" || *pairs == "" {
		log.Fatal("-input, -output and -pairs are required")
	}
	if err := export(*input, *output, *task, *pairs); err != nil {
		log.Fatal(err)
	}
}

func readTimeline(path, pairPath string) ([]float64, [][2]int, error) {
	reader, err := npz.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer reader.Close()
	var stamps []int64
	if err := reader.Read("timestamp_ns.npy", &stamps); err != nil {
		return nil, nil, err
	}
	data, err := os.ReadFile(pairPath)
	if err != nil {
		return nil, nil, err
	}
	var pairs [][3]int64
	if err := json.Unmarshal(data, &pairs); err != nil {
		return nil, nil, err
	}
	if len(stamps) == 0 || len(stamps) != len(pairs) {
		return nil, nil, fmt.Errorf("stereo map has %d rows, pose has %d", len(pairs), len(stamps))
	}
	target := make([]float64, len(stamps))
	frameMap := make([][2]int, len(stamps))
	for i, stamp := range stamps {
		if stamp != pairs[i][2] || (i > 0 && stamp <= stamps[i-1]) {
			return nil, nil, fmt.Errorf("stereo/pose timestamp mismatch at row %d", i)
		}
		target[i] = float64(stamp) / 1e9
		frameMap[i] = [2]int{int(pairs[i][0]), int(pairs[i][1])}
	}
	return target, frameMap, nil
}

func copyFile(source, dest string) error {
	input, err := os.Open(source)
	if err != nil {
		return err
	}
	defer input.Close()
	output, err := os.Create(dest)
	if err != nil {
		return err
	}
	_, copyErr := io.Copy(output, input)
	closeErr := output.Close()
	if copyErr != nil {
		return copyErr
	}
	return closeErr
}

func export(input, output, task, pairPath string) error {
	path := func(name string) string { return filepath.Join(input, name) }
	target, pairs, err := readTimeline(path("WorldPose.npz"), pairPath)
	if err != nil {
		return fmt.Errorf("pose timeline: %w", err)
	}
	meta := path("meta_data.json")
	if _, err := os.Stat(meta); os.IsNotExist(err) {
		meta = ""
	}
	loadHand := func(side string) (*emf.Fingertips, *emf.Skeleton, []emf.InvalidEvent, error) {
		src, err := tactile.OpenNPZSource(path("tactile_raw_" + side + ".npz"))
		if err != nil {
			return nil, nil, nil, err
		}
		if err := src.AlignToFile(target, path(side+"_aligned.npz")); err != nil {
			return nil, nil, nil, err
		}
		fingertips, err := emf.LoadFingertips(path("emf_fingertips_" + side + "_raw.npz"))
		if err != nil {
			return nil, nil, nil, err
		}
		skeleton, err := emf.LoadSkeleton(path("emf_skeleton_" + side + "_raw.npz"))
		if err != nil {
			return nil, nil, nil, err
		}
		if meta == "" {
			return fingertips, skeleton, nil, nil
		}
		invalid, err := emf.LoadInvalidEvents(meta, side)
		return fingertips, skeleton, invalid, err
	}
	ftL, skL, invalidL, err := loadHand("left")
	if err != nil {
		return fmt.Errorf("left hand: %w", err)
	}
	ftR, skR, invalidR, err := loadHand("right")
	if err != nil {
		return fmt.Errorf("right hand: %w", err)
	}
	if err := emf.AlignSegment(emf.SegmentAlignInput{
		FingertipsLeft: ftL, FingertipsRight: ftR,
		SkeletonLeft: skL, SkeletonRight: skR,
		InvalidLeft: invalidL, InvalidRight: invalidR,
		TargetTs: target, Write: copyFile, OutputPrefix: input, MetaPath: meta,
	}); err != nil {
		return fmt.Errorf("align EMF: %w", err)
	}
	if err := AlignIMUCSV(path("ego_imu.csv"), path("ego_imu_aligned.csv"), target); err != nil {
		return fmt.Errorf("align IMU: %w", err)
	}
	result, err := lerobot.ConvertSegment(input, output, lerobot.ConvertOptions{
		GloveModel: "pro", TaskOverride: task, StereoFrameMap: pairs,
	})
	if err != nil {
		return fmt.Errorf("convert LeRobot: %w", err)
	}
	fmt.Printf("frames=%d fps=%d task=%q\n", result.FrameCount, result.FPS, result.SegmentTask)
	return nil
}
