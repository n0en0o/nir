// Package experiment compares diagnostic policies against simulator ground truth.
package experiment

import (
	"math"

	"github.com/n0en0o/nir/internal/diagnosis"
	"github.com/n0en0o/nir/internal/model"
)

var methods = []string{"proposed", "fixed", "adaptive", "crossed", "balanced_batch", "unpaired", "archive_stratified", "rerun", "rerun_fresh"}

// Diagnostic methods can request launches, but cannot inspect the scenario's truth.
type pairedRunner interface {
	Run(model.Action) model.Block
}
type singleRunner interface{ Single(t, e, v int) bool }

type rerunRunner interface {
	singleRunner
	RerunSame(t, e int) (failed, ok bool)
}

type outcome struct {
	results []diagnosis.Result
	cost    int
	blocks  int // additional paired blocks only
	singles int // all additional single-version launches
	setups  int // fresh environments prepared during diagnosis
}

// historyBlocks preserves generation order and never matches observations by outcome.
func historyBlocks(history []model.Observation) []model.Block {
	type blockKey struct{ id, env int }
	byKey := make(map[blockKey]int)
	var blocks []model.Block
	for _, obs := range history {
		key := blockKey{obs.Block, obs.E}
		pos, found := byKey[key]
		if !found {
			pos = len(blocks)
			byKey[key] = pos
			blocks = append(blocks, model.Block{ID: obs.Block, E: obs.E})
		}
		blocks[pos].Observations = append(blocks[pos].Observations, obs)
	}
	return blocks
}

func runPaired(cfg model.Config, world pairedRunner, history []model.Block, method string) outcome {
	engine := diagnosis.New(cfg)
	for _, block := range history {
		engine.Observe(block)
	}
	var out outcome
	for {
		out.results = engine.Results()
		action, ok := diagnosis.Next(cfg, out.results, cfg.Budget-out.cost, method)
		if !ok {
			return out
		}
		out.cost += cfg.Cost(action)
		out.blocks++
		out.setups++
		engine.Observe(world.Run(action))
	}
}

func cells(cfg model.Config) []diagnosis.Result {
	all := make([]diagnosis.Result, 0, len(cfg.Tests)*len(cfg.Envs))
	for e := range cfg.Envs {
		for t := range cfg.Tests {
			all = append(all, diagnosis.Result{Cell: model.Cell{T: t, E: e}, Decision: "undecided"})
		}
	}
	return all
}

// The operational rerun policy is triggered by a failing last historical new-version
// run in that cell, including a new-version outcome in a historical pair.
// Only that version supplies a trigger. Any success clears the alert. Three consecutive failures sustain it.
// A cell without a trigger, or with an unfinished attempt sequence, stays undecided.
// Neither terminal label carries a statistical guarantee.
func runRerun(cfg model.Config, world rerunRunner, history []model.Observation, fresh bool) outcome {
	lastFailed := make(map[model.Cell]bool)
	for _, obs := range history {
		if obs.Version == 1 {
			lastFailed[model.Cell{T: obs.T, E: obs.E}] = obs.Failure
		}
	}
	out := outcome{results: cells(cfg)}
	for i := range out.results {
		result := &out.results[i]
		t, e := result.Cell.T, result.Cell.E
		if !lastFailed[result.Cell] {
			continue
		}
		unit := cfg.Tests[t].Cost
		if fresh {
			unit += cfg.Envs[e].Setup
		}
		for attempt := 1; attempt <= 3 && unit <= cfg.Budget-out.cost; attempt++ {
			var failed bool
			if fresh {
				failed = world.Single(t, e, 1)
				out.setups++
			} else {
				var ok bool
				failed, ok = world.RerunSame(t, e)
				if !ok {
					break
				}
			}
			out.cost += unit
			out.singles++
			if !failed {
				result.Decision = "excluded"
				break
			}
			if attempt == 3 {
				result.Decision = "growth"
			}
		}
	}
	return out
}

// standaloneArchive uses only complete, preplanned single-version blocks from the
// simulator's known protocol. A duplicate block ID disqualifies all its records,
// including a paired archive, even when those records are in different environments.
// In a real log, independence and absence of outcome-dependent selection would
// need external justification; the metadata checks alone do not establish either.
type archiveSamples map[model.Cell][2][]bool

func standaloneArchive(cfg model.Config, history []model.Observation) archiveSamples {
	occurrences := make(map[int]int)
	for _, o := range history {
		occurrences[o.Block]++
	}
	samples := make(archiveSamples)
	for _, o := range history {
		if o.Block <= 0 || occurrences[o.Block] != 1 || o.Version < 0 || o.Version > 1 ||
			o.T < 0 || o.T >= len(cfg.Tests) || o.E < 0 || o.E >= len(cfg.Envs) ||
			o.Revision != model.TestRevision || o.Data != model.Fixture || o.State != model.ResetState {
			continue
		}
		cell := model.Cell{T: o.T, E: o.E}
		byVersion := samples[cell]
		byVersion[o.Version] = append(byVersion[o.Version], o.Failure)
		samples[cell] = byVersion
	}
	return samples
}

// Each comparison uses equally many independent launches of both versions in one
// environment. The archive-stratified comparator first consumes certified singles
// in historical order, and pays only for missing observations. The fresh-only
// comparator supplies an empty archive. A cell advances to a complete planned look
// at a time. With n observations per version the two-sided Hoeffding radius is
// sqrt(log(2MK/a)/n). Version launches are independent under the stationary model.
func runUnpaired(cfg model.Config, world singleRunner, archive archiveSamples) outcome {
	out := outcome{results: cells(cfg)}
	difference := make([]int, len(out.results))
	logFactor := math.Log(2*float64(len(out.results))*float64(len(cfg.Looks))) - math.Log(cfg.Alpha)
	for _, look := range cfg.Looks {
		for i := range out.results {
			result := &out.results[i]
			if result.Decision != "undecided" {
				continue
			}
			t, e := result.Cell.T, result.Cell.E
			unit := cfg.Envs[e].Setup + cfg.Tests[t].Cost
			byVersion := archive[result.Cell]
			// Only the first look entries of each archive arm may be used here.
			baseNeeded := look - max(result.N, min(look, len(byVersion[0])))
			newNeeded := look - max(result.N, min(look, len(byVersion[1])))
			affordable := (cfg.Budget - out.cost) / unit
			if baseNeeded > affordable || newNeeded > affordable-baseNeeded {
				continue
			}
			for k := result.N; k < look; k++ {
				for version, archived := range byVersion {
					var failed bool
					if k < len(archived) {
						failed = archived[k]
					} else {
						failed = world.Single(t, e, version)
					}
					if failed {
						difference[i] += 2*version - 1
					}
				}
			}
			fresh := baseNeeded + newNeeded
			out.cost += unit * fresh
			out.singles += fresh
			out.setups += fresh
			result.At, result.N = look, look
			result.Estimate = float64(difference[i]) / float64(look)
			r := math.Sqrt(logFactor / float64(look))
			result.Lower = math.Max(-1, result.Estimate-r)
			result.Upper = math.Min(1, result.Estimate+r)
			switch {
			case result.Lower > cfg.Epsilon:
				result.Decision = "growth"
			case result.Upper <= cfg.Epsilon:
				result.Decision = "excluded"
			}
		}
	}
	return out
}
