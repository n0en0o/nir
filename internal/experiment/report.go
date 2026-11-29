package experiment

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"time"

	"github.com/n0en0o/nir/internal/diagnosis"
	"github.com/n0en0o/nir/internal/generator"
	"github.com/n0en0o/nir/internal/model"
)

var tables = []struct {
	name   string
	header []string
}{
	{"summary.csv", append(append([]string{"scenario", "method", "repetitions"}, countHeaders()...),
		"fpr", "fnr", "undecided_positive_rate", "undecided_negative_rate", "undecided_rate", "mean_decided",
		"coverage_issued", "any_error_rate", "any_error_wilson95_low", "any_error_wilson95_high",
		"mean_cost", "p95_cost", "mean_blocks", "mean_singles", "mean_setups")},
	{"runs.csv", append([]string{"scenario", "method", "repetition", "seed", "cost", "blocks", "singles", "any_error", "setups"}, countHeaders()...)},
	{"history.csv", []string{"scenario", "test", "scope", "environment", "base_runs", "base_failures", "new_runs", "new_failures", "observed_difference", "comparable_pairs"}},
	{"example_cells.csv", []string{"scenario", "method", "repetition", "test", "environment", "truth", "decision", "n", "at", "estimate", "lower", "upper"}},
	{"timing.csv", []string{"scenario", "method", "repetitions", "mean_diagnostic_ms", "p95_diagnostic_ms"}},
}

type reports struct {
	writers map[string]*csv.Writer
	files   []*os.File
	err     error
}

func (r *reports) row(name string, fields ...string) {
	if r.err == nil {
		r.err = r.writers[name].Write(fields)
	}
}

func (r *reports) finish() error {
	for _, w := range r.writers {
		w.Flush()
		if r.err == nil {
			r.err = w.Error()
		}
	}
	for _, f := range r.files {
		if err := f.Close(); r.err == nil {
			r.err = err
		}
	}
	r.files = nil
	return r.err
}

// Run writes empirical metrics to CSV. Random output is reproducible; timing.csv
// deliberately measures host wall time and is the only nondeterministic artifact.
func Run(cfg model.Config, outDir string) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return err
	}
	lock := filepath.Join(outDir, ".nir-report.lock")
	if err := os.Mkdir(lock, 0700); err != nil {
		return fmt.Errorf("cannot lock output directory (if a previous process crashed, remove its abandoned %s): %w", lock, err)
	}
	defer os.Remove(lock)
	stage, err := os.MkdirTemp(outDir, ".nir-report-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(stage)

	r := &reports{writers: map[string]*csv.Writer{}}
	defer func() {
		for _, f := range r.files {
			_ = f.Close()
		}
	}()
	names := []string{"config.json"}
	for _, tab := range tables {
		names = append(names, tab.name)
	}
	for _, name := range names {
		dst := filepath.Join(outDir, name)
		if info, err := os.Lstat(dst); err == nil && !info.Mode().IsRegular() {
			return fmt.Errorf("cannot replace nonregular file %s", dst)
		} else if err != nil && !os.IsNotExist(err) {
			return err
		}
	}
	effective, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	if err = os.WriteFile(filepath.Join(stage, "config.json"), append(effective, '\n'), 0644); err != nil {
		return err
	}
	for _, tab := range tables {
		f, err := os.Create(filepath.Join(stage, tab.name))
		if err != nil {
			return err
		}
		r.files = append(r.files, f)
		r.writers[tab.name] = csv.NewWriter(f)
		r.row(tab.name, tab.header...)
	}
	seeds := rand.New(rand.NewSource(cfg.Seed))
	for _, s := range cfg.Scenarios {
		if err := runScenario(cfg, s, seeds, r); err != nil {
			return err
		}
	}
	if err := r.finish(); err != nil {
		return err
	}
	return publish(outDir, stage, names)
}

// While Run holds the output lock, preserve the last good reports until all
// newly staged reports have replaced them. On an ordinary rename failure the
// previous generation is restored. Unrelated output-directory files are untouched.
func publish(dir, stage string, names []string) error {
	type change struct {
		name                string
		previous, installed bool
	}
	var changes []change
	backupDir := filepath.Join(stage, "backup")
	if err := os.Mkdir(backupDir, 0700); err != nil {
		return err
	}
	rollback := func(reason error) error {
		errs := []error{reason}
		for i := len(changes) - 1; i >= 0; i-- {
			c := changes[i]
			dst := filepath.Join(dir, c.name)
			if c.installed {
				if err := os.Remove(dst); err != nil {
					errs = append(errs, err)
				}
			}
			if c.previous {
				if err := os.Rename(filepath.Join(backupDir, c.name), dst); err != nil {
					errs = append(errs, err)
				}
			}
		}
		return errors.Join(errs...)
	}
	for _, name := range names {
		dst := filepath.Join(dir, name)
		c := change{name: name}
		if _, err := os.Lstat(dst); err == nil {
			if err := os.Rename(dst, filepath.Join(backupDir, name)); err != nil {
				return rollback(err)
			}
			c.previous = true
		} else if !os.IsNotExist(err) {
			return rollback(err)
		}
		changes = append(changes, c)
		if err := os.Rename(filepath.Join(stage, name), dst); err != nil {
			return rollback(err)
		}
		changes[len(changes)-1].installed = true
	}
	return nil
}

func runScenario(cfg model.Config, s model.Scenario, seeds *rand.Rand, reports *reports) error {
	stats := make([]aggregate, len(methods))
	historyStats := make(map[model.Cell]*historyCount)
	design := cfg.Design()
	for rep := 0; rep < cfg.Repetitions; rep++ {
		seed := seeds.Int63()
		triggerWorld := generator.New(cfg, s, seed)
		history := triggerWorld.History()
		blocks := historyBlocks(history)
		for _, obs := range history {
			cell := model.Cell{T: obs.T, E: obs.E}
			if historyStats[cell] == nil {
				historyStats[cell] = &historyCount{}
			}
			historyStats[cell].add(obs)
		}
		for _, block := range blocks {
			if len(block.Observations) < 2 {
				continue
			}
			for _, pair := range diagnosis.ComparablePairs(design, block) {
				historyStats[pair.Cell].pairs++
			}
		}
		for m, method := range methods {
			world := generator.New(cfg, s, seed)
			start := time.Now()
			var out outcome
			switch method {
			case "rerun":
				out = runRerun(design, triggerWorld, history, false)
			case "rerun_fresh":
				out = runRerun(design, world, history, true)
			case "unpaired":
				out = runUnpaired(design, world, nil)
			case "archive_stratified":
				out = runUnpaired(design, world, standaloneArchive(design, history))
			default:
				out = runPaired(design, world, blocks, method)
			}
			elapsed := time.Since(start).Nanoseconds()
			if out.cost < 0 || out.cost > cfg.Budget {
				return fmt.Errorf("policy %s spent %d outside budget %d", method, out.cost, cfg.Budget)
			}
			var c counts
			for _, result := range out.results {
				t, e := result.Cell.T, result.Cell.E
				truth := world.Truth(t, e)
				c.add(result, truth, cfg.Epsilon)
				if rep == 0 {
					estimate, lo, hi := "NA", "NA", "NA"
					if result.At > 0 {
						estimate, lo, hi = decimal(result.Estimate), decimal(result.Lower), decimal(result.Upper)
					}
					reports.row("example_cells.csv", s.Name, method, "1", cfg.Tests[t].Name, cfg.Envs[e].Name,
						decimal(truth), result.Decision, strconv.Itoa(result.N), strconv.Itoa(result.At), estimate, lo, hi)
				}
			}
			stats[m].record(c, out, elapsed)
			fields := []string{s.Name, method, strconv.Itoa(rep + 1), integer(seed), strconv.Itoa(out.cost),
				strconv.Itoa(out.blocks), strconv.Itoa(out.singles), strconv.FormatBool(c.falseGrowth+c.falseClear > 0), strconv.Itoa(out.setups)}
			reports.row("runs.csv", append(fields, c.fields()...)...)
			if reports.err != nil {
				return reports.err
			}
		}
	}
	for m, method := range methods {
		a := stats[m]
		fields := append([]string{s.Name, method, strconv.Itoa(cfg.Repetitions)}, a.fields()...)
		reports.row("summary.csv", append(fields, a.rates()...)...)
		var total float64
		for _, ns := range a.elapsedNS {
			total += float64(ns)
		}
		sort.Slice(a.elapsedNS, func(i, j int) bool { return a.elapsedNS[i] < a.elapsedNS[j] })
		i := len(a.elapsedNS) - 1 - len(a.elapsedNS)/20
		reports.row("timing.csv", s.Name, method, strconv.Itoa(cfg.Repetitions),
			decimal(total/float64(cfg.Repetitions)/1e6), decimal(float64(a.elapsedNS[i])/1e6))
	}
	for t, test := range cfg.Tests {
		var pooled historyCount
		for e, env := range cfg.Envs {
			var h historyCount
			if found := historyStats[model.Cell{T: t, E: e}]; found != nil {
				h = *found
			}
			pooled.pairs += h.pairs
			for v := 0; v < 2; v++ {
				pooled.runs[v] += h.runs[v]
				pooled.failures[v] += h.failures[v]
			}
			fields := []string{s.Name, test.Name, "within_environment", env.Name}
			reports.row("history.csv", append(fields, h.fields()...)...)
		}
		fields := []string{s.Name, test.Name, "pooled", ""}
		reports.row("history.csv", append(fields, pooled.fields()...)...)
	}
	return reports.err
}
