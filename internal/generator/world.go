// Package generator simulates potential CI outcomes. Only the evaluation harness
// should call Truth; a diagnostic strategy sees observations and design metadata.
package generator

import (
	"math/rand/v2"
	"sort"

	"github.com/n0en0o/nir/internal/model"
)

// A draw supplies one block's potential outcomes, indexed by test, version
// and dependency. Only the serial stress case lets hidden replica state
// persist beyond a nominal reset.
type draw struct {
	hi, lo   uint64
	clock    int       // Count of prior blocks in this environment and stream.
	replicas [][2]bool // Serial stress only; valid until this stream's next draw.
}

const (
	intrinsicOld = iota + 1
	intrinsicNew
	dependencyShock
	secondVersion
	keepBaseReplica
	keepNewReplica
	redrawBaseReplica
	redrawNewReplica
	polluterBeforeBase
	polluterBeforeNew
)

func (b draw) event(domain, index int, p float64) bool {
	if p <= 0 {
		return false
	}
	if p >= 1 {
		return true
	}
	src := rand.NewPCG(b.hi^uint64(domain), b.lo^uint64(index))
	u := float64(src.Uint64()>>11) * (1.0 / (1 << 53))
	return u < p
}

type stream struct {
	rng                *rand.PCG
	clock              int
	replicas           [][2]bool
	shock, persistence float64
}

func (s *stream) next() draw {
	b := draw{hi: s.rng.Uint64(), lo: s.rng.Uint64(), clock: s.clock, replicas: s.replicas}
	// Each external replica starts in its stationary Bernoulli state. Advance
	// all groups, even when the strategy purchases data for only one of them.
	for g := range s.replicas {
		for v := 0; v < 2; v++ {
			if b.clock == 0 || !b.event(keepBaseReplica+v, g, s.persistence) {
				s.replicas[g][v] = b.event(redrawBaseReplica+v, g, s.shock)
			}
		}
	}
	s.clock++
	return b
}

const (
	freshScope   uint64 = 0
	singlesScope uint64 = 1
	archiveScope uint64 = 1 << 63
	retryScope   uint64 = archiveScope | 1
)

type heldState struct {
	available bool
	shocked   bool
}

type World struct {
	cfg           model.Config
	scenario      model.Scenario
	seed          int64
	affected      []bool
	groups        []int
	numGroups     int
	fresh         []stream
	nextID        int
	archivedTests [][]int
	held          []heldState
	retries       []stream
}

// New expects Config.Validate to have succeeded and s to be a scenario from cfg.
func New(cfg model.Config, s model.Scenario, seed int64) *World {
	w := &World{
		cfg: cfg, scenario: s, seed: seed,
		affected: make([]bool, len(cfg.Tests)), groups: make([]int, len(cfg.Tests)),
		nextID: 2 * model.HistoryAttempts * len(cfg.Tests) * len(cfg.Envs),
	}
	groupIDs := map[string]int{}
	for i, test := range cfg.Tests {
		g, ok := groupIDs[test.Group]
		if !ok {
			g = len(groupIDs)
			groupIDs[test.Group] = g
		}
		w.groups[i] = g
	}
	w.numGroups = len(groupIDs)
	for _, t := range s.Affected {
		w.affected[t] = true
	}
	if s.InitialPairs > 0 {
		w.archivedTests = make([][]int, len(cfg.Envs))
		if len(s.InitialCells) == 0 {
			for e := range cfg.Envs {
				for t := range cfg.Tests {
					w.archivedTests[e] = append(w.archivedTests[e], t)
				}
			}
		} else {
			for _, cell := range s.InitialCells {
				w.archivedTests[cell.E] = append(w.archivedTests[cell.E], cell.T)
			}
		}
		for _, ids := range w.archivedTests {
			if len(ids) > 0 {
				sort.Ints(ids)
				w.nextID += s.InitialPairs
			}
		}
	}
	w.fresh = w.newStreams(freshScope)
	return w
}

// Separate streams keep the historical log deterministic even if requested after
// fresh diagnostics. Strategies on the same seed share potential paired outcomes
// at the same local environment clock, including when their selected subsets differ.
func (w *World) newStreams(scope uint64) []stream {
	out := make([]stream, len(w.cfg.Envs))
	for i := range out {
		streamID := (2 * uint64(i)) | scope
		out[i].rng = rand.NewPCG(uint64(w.seed), streamID)
		if w.scenario.Kind == "serial" && scope != retryScope {
			out[i].replicas = make([][2]bool, w.numGroups)
			out[i].shock = w.cfg.Envs[i].Shock
			out[i].persistence = w.scenario.Persistence
		}
	}
	return out
}

func (w *World) intrinsic(t, version int) float64 {
	p := w.cfg.Tests[t].Base
	if version == 1 && w.affected[t] {
		p += w.scenario.Shift
	}
	return p
}

func (w *World) shocked(b draw, t, e, v int) bool {
	q := w.cfg.Envs[e].Shock
	group := w.groups[t]
	switch w.scenario.Kind {
	case "null", "rare", "regression":
		q = 0
	case "environment", "confounded":
		// Both versions see the same trouble, but distinct tests face independent shocks.
		group = t
	case "serial":
		return b.replicas[group][v]
	case "drift":
		// Each block advances local time once, regardless of its selected tests.
		if (b.clock/16)%2 == 0 {
			q = 0
		}
	case "test_order":
		// A fixed helper test can dirty the group's fixture. A victim is
		// exposed only when the helper precedes it in that version's suite.
		// The helper is part of the setup protocol for all selected subsets.
		if !b.event(polluterBeforeBase+v, group, 0.5) {
			return false
		}
	case "order":
		// The preceding execution may leave dirty shared state. Only the second
		// execution sees it; AB and BA are equally likely, and the next block resets it.
		newSecond := b.event(secondVersion, 0, 0.5)
		if (v == 1) != newSecond {
			q = 0
		}
	}
	return b.event(dependencyShock, group, q)
}

func (w *World) failure(b draw, t, e, v int) bool {
	return w.shocked(b, t, e, v) || b.event(intrinsicOld+v, t, w.intrinsic(t, v))
}

func (w *World) observation(b draw, t, e, v, id int) model.Observation {
	return model.Observation{
		T: t, E: e, Version: v, Block: id, Failure: w.failure(b, t, e, v),
		Revision: model.TestRevision, Data: model.Fixture, State: model.ResetState,
	}
}

// Run executes both versions in randomized order in a single reset block.
func (w *World) Run(a model.Action) model.Block {
	b := w.fresh[a.E].next()
	w.nextID++
	rows := make([]model.Observation, 0, 2*len(a.Tests))
	rows = w.pairedRows(rows, b, a, w.nextID)
	return model.Block{ID: w.nextID, E: a.E, Observations: rows}
}

func (w *World) pairedRows(rows []model.Observation, b draw, a model.Action, blockID int) []model.Observation {
	first := 0
	if !b.event(secondVersion, 0, 0.5) {
		first = 1
	}
	for _, t := range a.Tests {
		rows = append(rows,
			w.observation(b, t, a.E, first, blockID),
			w.observation(b, t, a.E, 1-first, blockID))
	}
	return rows
}

// Single executes one version in its own fresh block, with the same marginal
// version-specific distribution as in Run. Its unused counterpart is unobserved.
func (w *World) Single(t, e, v int) bool {
	w.nextID++
	b := w.fresh[e].next()
	return w.failure(b, t, e, v)
}

// RerunSame repeats the latest archived new-version attempt in its original
// environment. Only intrinsic failure is redrawn. An unavailable initial
// observation, including a call before History, returns ok=false.
func (w *World) RerunSame(t, e int) (failed, ok bool) {
	if t < 0 || t >= len(w.cfg.Tests) || e < 0 || e >= len(w.cfg.Envs) || w.held == nil {
		return false, false
	}
	state := w.held[e*len(w.cfg.Tests)+t]
	if !state.available {
		return false, false
	}
	if w.retries == nil {
		w.retries = w.newStreams(retryScope)
	}
	b := w.retries[e].next()
	return state.shocked || b.event(intrinsicNew, t, w.intrinsic(t, 1)), true
}

func (w *World) remember(b draw, t, e int) {
	w.held[e*len(w.cfg.Tests)+t] = heldState{available: true, shocked: w.shocked(b, t, e, 1)}
}

// Truth is the difference in marginal failure probabilities, new minus old.
// The serial case compares stationary marginals across replications. Within a
// realized path, the two external replicas can sustain different long runs. The
// usual independent-block guarantee does not apply to its diagnostic series.
func (w *World) Truth(t, e int) float64 {
	if !w.affected[t] {
		return 0
	}
	// Use the configured additive effect directly: subtracting two rounded
	// probabilities can misclassify an effect exactly equal to epsilon.
	delta := w.scenario.Shift
	if w.scenario.Kind == "mixed" {
		return (1 - w.cfg.Envs[e].Shock) * delta
	}
	return delta
}

// History returns standalone attempts followed, when configured, by complete
// preplanned paired blocks. No two standalone rows share a block ID. The
// confounded case has only old/A and new/B. In the serial stress case, the
// standalone log, paired archive and paid series start separate replica chains.
func (w *World) History() []model.Observation {
	hist := w.newStreams(singlesScope)
	w.held = make([]heldState, len(w.cfg.Tests)*len(w.cfg.Envs))
	capacity := 2 * model.HistoryAttempts * len(w.cfg.Tests)
	if w.scenario.Kind != "confounded" {
		capacity *= len(w.cfg.Envs)
	}
	for _, tests := range w.archivedTests {
		capacity += 2 * len(tests) * w.scenario.InitialPairs
	}
	out := make([]model.Observation, 0, capacity)
	for pass := 0; pass < model.HistoryAttempts; pass++ {
		for e := range w.cfg.Envs {
			for t := range w.cfg.Tests {
				for v := 0; v <= 1; v++ {
					if w.scenario.Kind == "confounded" && e != v {
						continue
					}
					b := hist[e].next()
					out = append(out, w.observation(b, t, e, v, len(out)+1))
					if v == 1 {
						w.remember(b, t, e)
					}
				}
			}
		}
	}
	if w.scenario.InitialPairs == 0 {
		return out
	}
	archive := w.newStreams(archiveScope)
	blockID := len(out)
	for pass := 0; pass < w.scenario.InitialPairs; pass++ {
		for e, tests := range w.archivedTests {
			if len(tests) == 0 {
				continue
			}
			b := archive[e].next()
			blockID++
			out = w.pairedRows(out, b, model.Action{E: e, Tests: tests}, blockID)
			for _, t := range tests {
				w.remember(b, t, e)
			}
		}
	}
	return out
}
