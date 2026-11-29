package diagnosis

import (
	"math"
	"reflect"
	"testing"

	"github.com/n0en0o/nir/internal/model"
)

func example() model.Config {
	return model.Config{
		Tests: []model.Test{{Name: "first", Group: "db", Cost: 1}, {Name: "second", Group: "db", Cost: 1}},
		Envs:  []model.Env{{Name: "normal", Setup: 4}},
		Looks: []int{100, 400}, Alpha: .05, Epsilon: .05,
	}
}

func observation(t, env, id, v int, fail bool) model.Observation {
	return model.Observation{T: t, E: env, Version: v, Block: id, Revision: "t-v1", Data: "fixture", State: "snapshot", Failure: fail}
}

func block(id int, differences ...int) model.Block {
	b := model.Block{ID: id, E: 0}
	for t, d := range differences {
		b.Observations = append(b.Observations, observation(t, 0, id, 0, d < 0), observation(t, 0, id, 1, d > 0))
	}
	return b
}

func TestReferenceExampleAndCheckpointFreeze(t *testing.T) {
	e := New(example())
	for id := 1; id <= 400; id++ {
		d := 0
		slot := (id - 1) % 100
		if slot < 30 {
			d = 1
		} else if slot < 35 {
			d = -1
		}
		e.Observe(block(id, d))
		r := e.Results()[0]
		if id == 99 && (r.At != 0 || r.Decision != Undecided || r.Lower != -1 || r.Upper != 1) {
			t.Fatalf("decision before look: %+v", r)
		}
		if id == 100 || id == 399 {
			if r.At != 100 || r.Decision != Undecided || r.Estimate != .25 || math.Abs(r.Lower+.0685961) > .000001 {
				t.Fatalf("intermediate snapshot at n=%d: %+v", id, r)
			}
		}
	}
	r := e.Results()[0]
	if r.N != 400 || r.At != 400 || r.Decision != Growth || math.Abs(r.Lower-.09070195) > 1e-7 || math.Abs(r.Upper-.40929805) > 1e-7 {
		t.Fatalf("final checkpoint: %+v", r)
	}
	e.Observe(block(401, -1))
	after := e.Results()[0]
	r.N++
	if r != after {
		t.Fatalf("decision changed after extra scheduled pair: %+v", after)
	}
}

func TestThresholdAndNullExclusion(t *testing.T) {
	if Classify(.05, .1, .05) != Undecided || Classify(-.1, .05, .05) != Excluded {
		t.Fatal("growth must be strict, exclusion includes equality")
	}
	cfg := example()
	cfg.Looks = []int{100, 4061}
	e := New(cfg)
	for id := 1; id <= 4061; id++ {
		e.Observe(block(id, 0))
	}
	if r := e.Results()[0]; r.Decision != Excluded || r.Upper > .05 || r.At != 4061 {
		t.Fatalf("expected exclusion at 4061: %+v", r)
	}
}

func TestComparabilityAndAtomicReplay(t *testing.T) {
	cfg := example()
	cases := map[string]func(*model.Block){
		"missing version":   func(b *model.Block) { b.Observations = append(b.Observations[:1], b.Observations[2:]...) },
		"duplicate version": func(b *model.Block) { b.Observations = append(b.Observations, b.Observations[0]) },
		"wrong version":     func(b *model.Block) { b.Observations[0].Version = 2 },
		"blank revision":    func(b *model.Block) { b.Observations[0].Revision = "" },
		"changed test":      func(b *model.Block) { b.Observations[0].Revision = "new test" },
		"changed fixture":   func(b *model.Block) { b.Observations[0].Data = "other" },
		"changed state":     func(b *model.Block) { b.Observations[0].State = "dirty" },
		"other environment": func(b *model.Block) { b.Observations[0].E = 1 },
		"other block":       func(b *model.Block) { b.Observations[0].Block = 2 },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			e := New(cfg)
			b := block(1, 1, -1)
			mutate(&b)
			pairs := ComparablePairs(cfg, b)
			if len(pairs) != 1 || pairs[0].Cell.T != 1 || pairs[0].D != -1 {
				t.Fatalf("bad pair rejection: %+v", pairs)
			}
			e.Observe(b)
			e.Observe(block(1, 1, -1))
			results := e.Results()
			if results[0].N != 0 || results[1].N != 1 {
				t.Fatalf("invalid or resubmitted block counted: %+v", results)
			}
		})
	}
}

func TestPlannerBudgetCoverageAndTie(t *testing.T) {
	cfg := example()
	cfg.Looks = []int{1, 4}
	results := New(cfg).Results()
	a, ok := Next(cfg, results, 8, "proposed")
	if !ok || !reflect.DeepEqual(a.Tests, []int{0, 1}) || cfg.Cost(a) != 8 {
		t.Fatalf("expected one shared setup: %+v", a)
	}
	a, ok = Next(cfg, results, 6, "proposed")
	if !ok || !reflect.DeepEqual(a.Tests, []int{0}) {
		t.Fatalf("singleton tie failed: %+v", a)
	}
	for _, s := range []string{"fixed", "adaptive", "crossed", "balanced_batch", "proposed"} {
		if _, ok := Next(cfg, results, 5, s); ok {
			t.Fatalf("%s broke budget", s)
		}
	}
	cfg.Looks = []int{100}
	for _, s := range []string{"fixed", "adaptive", "crossed", "balanced_batch", "proposed"} {
		if _, ok := Next(cfg, results, 599, s); ok {
			t.Fatalf("%s cannot reach even one checkpoint", s)
		}
	}
}

func TestEstimationPrioritySkipsResolved(t *testing.T) {
	cfg := example()
	cfg.Looks = []int{2, 4}
	r := New(cfg).Results()
	for i := range r {
		r[i].N = 2
		r[i].At = 2
	}
	r[0].Decision = Growth
	a, ok := Next(cfg, r, 12, "proposed")
	if !ok || !reflect.DeepEqual(a.Tests, []int{1}) {
		t.Fatalf("scheduled resolved work: %+v", a)
	}
	a, ok = Next(cfg, r, 12, "crossed")
	if !ok || len(a.Tests) != 2 {
		t.Fatalf("crossed must keep fixed suite: %+v", a)
	}
}

func TestAdaptiveUsesOnlyAvailableCheckpoint(t *testing.T) {
	cfg := example()
	cfg.Looks = []int{100, 400}
	r := New(cfg).Results()
	for i := range r {
		r[i].N, r[i].At = 100, 100
	}
	r[0].Estimate, r[1].Estimate = .06, .27
	a, ok := Next(cfg, r, 300*6, "adaptive")
	if !ok || !reflect.DeepEqual(a.Tests, []int{1}) {
		t.Fatalf("should prefer a forecast crossing at the next look: %+v", a)
	}
	for i := range r {
		r[i].N = 400
	}
	for _, method := range []string{"fixed", "crossed", "proposed", "balanced_batch", "adaptive"} {
		if _, ok := Next(cfg, r, 1_000_000, method); ok {
			t.Fatalf("%s requested runs past the last checkpoint", method)
		}
	}
}

func TestBalancedSchedules(t *testing.T) {
	cfg := example()
	cfg.Looks = []int{4}
	cfg.Envs = append(cfg.Envs, model.Env{Name: "stress", Setup: 7})
	for _, tc := range []struct {
		method string
		wanted []model.Action
	}{
		{"fixed", []model.Action{{E: 0, Tests: []int{0}}, {E: 0, Tests: []int{1}}, {E: 1, Tests: []int{0}}, {E: 1, Tests: []int{1}}}},
		{"crossed", []model.Action{{E: 0, Tests: []int{0, 1}}, {E: 1, Tests: []int{0, 1}}}},
	} {
		r := New(cfg).Results()
		for _, want := range tc.wanted {
			got, ok := Next(cfg, r, 1000, tc.method)
			if !ok || !reflect.DeepEqual(got, want) {
				t.Fatalf("%s schedule: got %+v want %+v", tc.method, got, want)
			}
			for _, test := range got.Tests {
				r[got.E*len(cfg.Tests)+test].N++
			}
		}
	}
}

func TestBalancedBatchSharesSetupAndFallsBack(t *testing.T) {
	cfg := example()
	cfg.Looks = []int{2, 4}
	cfg.Envs = append(cfg.Envs, model.Env{Name: "busy", Setup: 4})
	r := New(cfg).Results()
	// Cell 0 in env 1 is less sampled; settled and unreachable cells are omitted.
	r[0].N, r[1].N = 1, 1
	got, ok := Next(cfg, r, 20, "balanced_batch")
	if !ok || !reflect.DeepEqual(got, model.Action{E: 1, Tests: []int{0, 1}}) {
		t.Fatalf("expected both cells in env 1: %+v", got)
	}
	r[2].Decision = Excluded
	got, ok = Next(cfg, r, 20, "balanced_batch")
	if !ok || !reflect.DeepEqual(got, model.Action{E: 1, Tests: []int{1}}) {
		t.Fatalf("settled cell must be skipped: %+v", got)
	}
	r = New(cfg).Results()
	// Full group costs 8. With 12 left, that leaves 4 < 6 for a follow-up.
	got, ok = Next(cfg, r, 12, "balanced_batch")
	if !ok || !reflect.DeepEqual(got, model.Action{E: 0, Tests: []int{0}}) {
		t.Fatalf("fallback tie: %+v", got)
	}
}

func TestCrossedBalancesLeastCoveredTestRegardlessOfOrder(t *testing.T) {
	cfg := example()
	cfg.Looks = []int{128, 256}
	cfg.Envs = append(cfg.Envs, model.Env{Name: "second", Setup: 4})
	for _, warm := range []int{0, 1} {
		results := New(cfg).Results()
		results[warm].N = 128
		for _, wantedEnv := range []int{0, 1} {
			a, ok := Next(cfg, results, 2000, "crossed")
			if !ok || a.E != wantedEnv || !reflect.DeepEqual(a.Tests, []int{0, 1}) {
				t.Fatalf("warm test %d: got %+v, want complete suite in env %d", warm, a, wantedEnv)
			}
			for _, test := range a.Tests {
				results[a.E*len(cfg.Tests)+test].N++
			}
		}
	}
}

func TestProtocolIsPinnedAcrossBlocksPerCell(t *testing.T) {
	for name, change := range map[string]func(*model.Observation){
		"test revision":  func(o *model.Observation) { o.Revision = "suite-v2" },
		"input data":     func(o *model.Observation) { o.Data = "other fixture" },
		"reset protocol": func(o *model.Observation) { o.State = "other snapshot" },
	} {
		t.Run(name, func(t *testing.T) {
			cfg := example()
			cfg.Looks = []int{2}
			e := New(cfg)
			bad := block(1, 1)
			change(&bad.Observations[0]) // An invalid first block must not pin the cell.
			e.Observe(bad)
			e.Observe(block(2, 1, 0))
			other := block(3, -1, 0)
			for i := range other.Observations {
				if other.Observations[i].T == 0 {
					change(&other.Observations[i])
				}
			}
			e.Observe(other)
			r := e.Results()
			if r[0].N != 1 || r[0].At != 0 || r[1].N != 2 || r[1].At != 2 {
				t.Fatalf("changed protocol or unaffected neighbor mishandled: %+v", r)
			}
			e.Observe(block(4, 1, 0))
			r = e.Results()
			if r[0].N != 2 || r[0].At != 2 || r[0].Estimate != 1 {
				t.Fatalf("original protocol should resume: %+v", r[0])
			}
		})
	}
}
