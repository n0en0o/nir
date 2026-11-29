package diagnosis

import (
	"math"
	"sort"

	"github.com/n0en0o/nir/internal/model"
)

func singleton(r Result) model.Action {
	return model.Action{E: r.Cell.E, Tests: []int{r.Cell.T}}
}

func nextLook(looks []int, n int) int {
	k := sort.Search(len(looks), func(i int) bool { return looks[i] > n })
	if k == len(looks) {
		return 0
	}
	return looks[k]
}

// Next chooses one independent block. Results must be in Engine.Results order.
// The fixed and crossed strategies use predetermined balanced schedules. The
// adaptive comparator buys individual cells according to distance from the
// threshold. The proposed strategy can share one setup among several tests.
func Next(cfg model.Config, results []Result, remaining int, strategy string) (model.Action, bool) {
	if remaining <= 0 || len(results) != len(cfg.Tests)*len(cfg.Envs) || len(cfg.Looks) == 0 {
		return model.Action{}, false
	}
	// Even the cheapest way to add a pair for a cell costs at least its
	// singleton block. If no open cell can reach a look, spending cannot help.
	open := make([]bool, len(results))
	any := false
	for i, r := range results {
		next := nextLook(cfg.Looks, r.N)
		if r.Decision == Undecided && next > 0 && next-r.N <= remaining/cfg.Cost(singleton(r)) {
			open[i], any = true, true
		}
	}
	if !any {
		return model.Action{}, false
	}
	switch strategy {
	case "fixed", "crossed":
		return balanced(cfg, results, remaining, strategy == "crossed")
	case "balanced_batch":
		return balancedBatch(cfg, results, open, remaining)
	case "adaptive":
		return adaptive(cfg, results, open)
	case "proposed":
		return grouped(cfg, results, open, remaining)
	default:
		return model.Action{}, false
	}
}

// Equal proportions are independent of observed outcomes. When the next entry
// of the fixed schedule is unaffordable, the schedule is exhausted. All policies
// may terminate early once the common stopping rule in Next is satisfied.
func balanced(cfg model.Config, results []Result, remaining int, crossed bool) (model.Action, bool) {
	// A crossed block targets the environment of the globally least-sampled
	// cell, equivalently the smallest per-environment minimum. History can
	// leave different counts for tests in the same environment.
	best := 0
	for i := 1; i < len(results); i++ {
		if results[i].N < results[best].N {
			best = i
		}
	}
	action := singleton(results[best])
	if crossed {
		action.Tests = make([]int, len(cfg.Tests))
		for t := range cfg.Tests {
			action.Tests[t] = t
		}
	}
	return action, cfg.Cost(action) <= remaining
}

// balancedBatch amortizes setup and stops resolved cells just like the
// proposed planner, but does not rank tests by gain or cost. Select the
// environment with the least-sampled reachable cell (ties by environment ID).
// Try all reachable open cells there. If that batch cannot fund any next look,
// fall back to the least-sampled singleton there (ties by test ID).
func balancedBatch(cfg model.Config, results []Result, open []bool, remaining int) (model.Action, bool) {
	best := -1
	for i, r := range results {
		if open[i] && (best < 0 || r.N < results[best].N) {
			best = i
		}
	}
	if best < 0 {
		return model.Action{}, false
	}
	env := results[best].Cell.E
	start := env * len(cfg.Tests)
	batch := model.Action{E: env}
	for t := range cfg.Tests {
		if open[start+t] {
			batch.Tests = append(batch.Tests, t)
		}
	}
	cost := cfg.Cost(batch)
	if cost <= remaining {
		for _, t := range batch.Tests {
			if canReachAfter(cfg, results[start+t], remaining-cost) {
				return batch, true
			}
		}
	}
	return singleton(results[best]), true
}

// The selected action supplies one pair; later singleton actions provide the
// cheapest way to bring this individual cell to its next checkpoint.
func canReachAfter(cfg model.Config, r Result, remainder int) bool {
	needed := nextLook(cfg.Looks, r.N) - r.N - 1
	return needed <= remainder/cfg.Cost(singleton(r))
}

// The constant factor in r(n) is common to all cells and cancels in rankings.
func widthDrop(n int) float64 {
	return 1/math.Sqrt(float64(n)) - 1/math.Sqrt(float64(n+1))
}

type ranked struct {
	action model.Action
	tier   int
	score  float64
	cost   int
	ok     bool
}

// In exact score ties prefer cheaper actions, then earlier environment and
// lexicographically smaller test IDs. All candidate test lists are sorted.
func (b *ranked) consider(a model.Action, tier int, score float64, cost int) {
	if b.ok {
		if tier < b.tier || tier == b.tier && score < b.score {
			return
		}
		if tier == b.tier && score == b.score {
			if cost > b.cost {
				return
			}
			if cost == b.cost && !orderedBefore(a, b.action) {
				return
			}
		}
	}
	*b = ranked{action: a, tier: tier, score: score, cost: cost, ok: true}
}

func orderedBefore(a, b model.Action) bool {
	if a.E != b.E {
		return a.E < b.E
	}
	for i, v := range a.Tests {
		if i >= len(b.Tests) {
			return false
		}
		if v != b.Tests[i] {
			return v < b.Tests[i]
		}
	}
	return len(a.Tests) < len(b.Tests)
}

func grouped(cfg model.Config, results []Result, open []bool, remaining int) (model.Action, bool) {
	var best ranked
	width := len(cfg.Tests)
	for env := range cfg.Envs {
		all := make([]int, 0, width)
		byGroup := make(map[string][]int)
		consider := func(tests []int) {
			if len(tests) == 0 {
				return
			}
			a := model.Action{E: env, Tests: tests}
			cost := cfg.Cost(a)
			if cost > remaining {
				return
			}
			newCells := 0
			gain := 0.0
			canAdvance := false
			for _, t := range tests {
				r := results[env*width+t]
				// This action must leave enough budget to reach a checkpoint
				// in at least one participating cell, even with solo follow-ups.
				if canReachAfter(cfg, r, remaining-cost) {
					canAdvance = true
				}
				if r.N == 0 {
					newCells++
				} else {
					gain += widthDrop(r.N)
				}
			}
			if !canAdvance {
				return
			}
			if newCells > 0 {
				best.consider(a, 2, float64(newCells)/float64(cost), cost)
			} else {
				best.consider(a, 1, gain/float64(cost), cost)
			}
		}
		for t, test := range cfg.Tests {
			if !open[env*width+t] {
				continue
			}
			all = append(all, t)
			byGroup[test.Group] = append(byGroup[test.Group], t)
			consider([]int{t})
		}
		for _, tests := range byGroup {
			if len(tests) > 1 && len(tests) < len(all) {
				consider(tests)
			}
		}
		if len(all) > 1 {
			consider(all)
		}
	}
	return best.action, best.ok
}

// A single-cell comparator. First give each reachable cell a pilot look,
// balancing sample counts. Afterwards predict when its *current checkpoint*
// estimate would cross either boundary assuming the observed effect persisted.
// The prediction ranks actions; it never supplies a statistical decision.
func adaptive(cfg model.Config, results []Result, open []bool) (model.Action, bool) {
	var best ranked
	for i, r := range results {
		if !open[i] {
			continue
		}
		a := singleton(r)
		cost := cfg.Cost(a)
		if r.At == 0 {
			best.consider(a, 3, -float64(r.N), cost)
			continue
		}
		found := false
		for _, n := range cfg.Looks {
			if n <= r.N {
				continue
			}
			h := Radius(n, len(results), len(cfg.Looks), cfg.Alpha)
			if Classify(math.Max(-1, r.Estimate-h), math.Min(1, r.Estimate+h), cfg.Epsilon) != Undecided {
				best.consider(a, 2, 1/(float64(n-r.N)*float64(cost)), cost)
				found = true
				break
			}
		}
		if !found {
			best.consider(a, 1, widthDrop(r.N)/float64(cost), cost)
		}
	}
	return best.action, best.ok
}
