// Command exact compares the implementable policy with a known-law oracle on two tests.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/n0en0o/nir/internal/configfile"
	"github.com/n0en0o/nir/internal/exact"
)

func run() error {
	path := flag.String("config", "configs/exact.json", "two-test experiment with a joint outcome distribution")
	flag.Parse()
	if flag.NArg() != 0 {
		return fmt.Errorf("unexpected positional arguments")
	}
	var cfg exact.Config
	if err := configfile.Read(*path, &cfg); err != nil {
		return err
	}
	report, err := exact.Solve(cfg)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
