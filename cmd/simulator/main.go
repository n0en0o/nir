// Command simulator compares CI diagnostic policies against known simulation truth.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/n0en0o/nir/internal/configfile"
	"github.com/n0en0o/nir/internal/experiment"
	"github.com/n0en0o/nir/internal/model"
)

func run() error {
	config := flag.String("config", "configs/study.json", "experiment configuration")
	out := flag.String("out", "results/study", "directory for the CSV reports and effective configuration")
	budget := flag.Int("budget", 0, "override total additional cost per diagnostic series")
	repetitions := flag.Int("reps", 0, "override number of independent series per scenario")
	flag.Parse()
	if flag.NArg() != 0 {
		return fmt.Errorf("unexpected positional arguments")
	}
	var cfg model.Config
	if err := configfile.Read(*config, &cfg); err != nil {
		return err
	}
	flag.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "budget":
			cfg.Budget = *budget
		case "reps":
			cfg.Repetitions = *repetitions
		}
	})
	if err := experiment.Run(cfg, *out); err != nil {
		return err
	}
	fmt.Printf("Completed %d scenarios × %d repetitions. Results: %s\n", len(cfg.Scenarios), cfg.Repetitions, *out)
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
