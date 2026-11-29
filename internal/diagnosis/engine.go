// Package diagnosis consumes observable run metadata and binary outcomes.
// It has no access to the generator's parameters or to the scenario truth.
package diagnosis

import (
	"math"

	"github.com/n0en0o/nir/internal/model"
)

const (
	Growth    = "growth"
	Excluded  = "excluded"
	Undecided = "undecided"
)

// Result describes one test in one environment. N counts valid pairs received,
// including extra executions in fixed schedules. At, Estimate, Lower and Upper
// refer to the last evaluated checkpoint, frozen once a decision is reached.
type Result struct {
	Cell                   model.Cell
	N, At                  int
	Estimate, Lower, Upper float64
	Decision               string
}

type protocol struct{ revision, data, reset string }

type Engine struct {
	cfg       model.Config
	results   []Result
	sums      []int
	protocols []protocol
	radii     map[int]float64
	seen      map[int]struct{}
}

// New requires a configuration that has already passed validation.
func New(cfg model.Config) *Engine {
	m := len(cfg.Tests) * len(cfg.Envs)
	e := &Engine{cfg: cfg, sums: make([]int, m), protocols: make([]protocol, m), radii: make(map[int]float64), seen: make(map[int]struct{})}
	for env := range cfg.Envs {
		for t := range cfg.Tests {
			e.results = append(e.results, Result{Cell: model.Cell{T: t, E: env}, Lower: -1, Upper: 1, Decision: Undecided})
		}
	}
	for _, n := range cfg.Looks {
		e.radii[n] = Radius(n, m, len(cfg.Looks), cfg.Alpha)
	}
	return e
}

// Radius is the two-sided Hoeffding radius for D in [-1,1], with equal
// Bonferroni shares for all declared cells and all declared checkpoints.
func Radius(n, cells, looks int, alpha float64) float64 {
	return math.Sqrt(2 * (math.Log(2*float64(cells)*float64(looks)) - math.Log(alpha)) / float64(n))
}

// Interval gives the simultaneous interval at a predeclared checkpoint.
// The caller must supply a positive n and a validated configuration.
func Interval(cfg model.Config, n, sum int) (estimate, lower, upper float64) {
	return interval(n, sum, Radius(n, len(cfg.Tests)*len(cfg.Envs), len(cfg.Looks), cfg.Alpha))
}

func interval(n, sum int, radius float64) (estimate, lower, upper float64) {
	estimate = float64(sum) / float64(n)
	return estimate, math.Max(-1, estimate-radius), math.Min(1, estimate+radius)
}

// Classify identifies changes strictly exceeding the practical threshold.
func Classify(lower, upper, threshold float64) string {
	if lower > threshold {
		return Growth
	}
	if upper <= threshold {
		return Excluded
	}
	return Undecided
}

// ComparablePairs accepts a complete, predeclared block submitted as a unit.
// Block IDs certify an experimental protocol; equality of metadata by itself
// cannot establish that the environment was reset or that blocks are independent.
func ComparablePairs(cfg model.Config, b model.Block) []model.Pair {
	var pairs []model.Pair
	visitPairs(cfg, b, func(pair model.Pair, _ protocol) { pairs = append(pairs, pair) })
	return pairs
}

func visitPairs(cfg model.Config, b model.Block, accept func(model.Pair, protocol)) {
	if b.ID <= 0 || b.E < 0 || b.E >= len(cfg.Envs) {
		return
	}
	type both struct {
		versions [2]*model.Observation
		invalid  bool
	}
	byTest := make([]both, len(cfg.Tests))
	for j := range b.Observations {
		o := &b.Observations[j]
		if o.T < 0 || o.T >= len(byTest) {
			continue
		}
		pair := &byTest[o.T]
		if o.E != b.E || o.Block != b.ID || o.Version < 0 || o.Version > 1 ||
			o.Revision == "" || o.Data == "" || o.State == "" {
			pair.invalid = true
			continue
		}
		if pair.versions[o.Version] != nil {
			pair.invalid = true
		}
		pair.versions[o.Version] = o
	}
	for t, candidate := range byTest {
		base, next := candidate.versions[0], candidate.versions[1]
		if candidate.invalid || base == nil || next == nil || base.Revision != next.Revision ||
			base.Data != next.Data || base.State != next.State {
			continue
		}
		d := 0
		if next.Failure {
			d++
		}
		if base.Failure {
			d--
		}
		accept(model.Pair{Cell: model.Cell{T: t, E: b.E}, D: d}, protocol{base.Revision, base.Data, base.State})
	}
}

// Observe consumes each valid block ID at most once. Subsequent submissions
// (even a fragment of an earlier incomplete block) cannot add observations.
func (e *Engine) Observe(b model.Block) {
	if b.ID <= 0 || b.E < 0 || b.E >= len(e.cfg.Envs) {
		return
	}
	if _, exists := e.seen[b.ID]; exists {
		return
	}
	e.seen[b.ID] = struct{}{}
	visitPairs(e.cfg, b, func(p model.Pair, key protocol) {
		i := p.Cell.E*len(e.cfg.Tests) + p.Cell.T
		r := &e.results[i]
		// Only complete, eligible pairs may establish a cell's protocol.
		// A later block can match internally but estimate a different effect.
		if r.N == 0 {
			e.protocols[i] = key
		} else if e.protocols[i] != key {
			return
		}
		r.N++
		if r.Decision != Undecided {
			return
		}
		e.sums[i] += p.D
		radius, checkpoint := e.radii[r.N]
		if !checkpoint {
			return
		}
		r.At = r.N
		r.Estimate, r.Lower, r.Upper = interval(r.N, e.sums[i], radius)
		r.Decision = Classify(r.Lower, r.Upper, e.cfg.Epsilon)
	})
}

func (e *Engine) Results() []Result {
	return append([]Result(nil), e.results...)
}
