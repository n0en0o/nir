package generator

import (
	"math"
	"reflect"
	"testing"

	"github.com/n0en0o/nir/internal/model"
)

func example() model.Config {
	return model.Config{
		Tests: []model.Test{{Name: "a", Group: "db", Cost: 1}, {Name: "b", Group: "db", Cost: 1}, {Name: "c", Group: "http", Cost: 1}},
		Envs:  []model.Env{{Name: "A", Shock: 0.2}, {Name: "B", Shock: 0.5}},
	}
}

func TestSharedShocksAndReset(t *testing.T) {
	c := example()
	w := New(c, model.Scenario{Kind: "dependent"}, 21)
	otherGroupDiff, bothGroupsFail := 0, 0
	for i := 0; i < 1000; i++ {
		b := w.Run(model.Action{E: 1, Tests: []int{0, 1, 2}})
		first := b.Observations[0].Failure
		for _, o := range b.Observations[:4] {
			if o.Failure != first || o.Block != b.ID {
				t.Fatal("shared service shock or block ID is inconsistent")
			}
		}
		if b.Observations[4].Failure != first {
			otherGroupDiff++
		}
		if first && b.Observations[4].Failure {
			bothGroupsFail++
		}
	}
	if otherGroupDiff < 400 || otherGroupDiff > 600 || bothGroupsFail < 180 || bothGroupsFail > 320 {
		t.Fatalf("independent group controls differ in %d, co-fail in %d", otherGroupDiff, bothGroupsFail)
	}
}

func TestMixedMarginalsAndTrueEffect(t *testing.T) {
	c := example()
	c.Tests[0].Base = 0.05
	w := New(c, model.Scenario{Kind: "mixed", Shift: 0.15, Affected: []int{0}}, 121)
	if got := w.Truth(0, 0); math.Abs(got-0.12) > 1e-12 {
		t.Fatalf("true effect = %f", got)
	}
	if w.Truth(1, 0) != 0 {
		t.Fatal("unaffected test has a version effect")
	}
	const blocks = 50000
	var failures [2]int
	for i := 0; i < blocks; i++ {
		b := w.Run(model.Action{E: 0, Tests: []int{0}})
		for _, o := range b.Observations {
			if o.Failure {
				failures[o.Version]++
			}
		}
	}
	for v, p := range []float64{0.24, 0.36} {
		if got := float64(failures[v]) / blocks; math.Abs(got-p) > 0.01 {
			t.Fatalf("version %d: observed %.4f, expected %.4f", v, got, p)
		}
	}
}

func TestHistoryIsolationAndConfounding(t *testing.T) {
	c := example()
	s := model.Scenario{Kind: "confounded"}
	a, b := New(c, s, 1), New(c, s, 1)
	h := a.History()
	count := map[[2]int]int{}
	for i, o := range h {
		if o.Block != i+1 || o.E != o.Version {
			t.Fatalf("invalid history row %+v", o)
		}
		count[[2]int{o.T, o.Version}]++
	}
	for tID := range c.Tests {
		for v := 0; v <= 1; v++ {
			if count[[2]int{tID, v}] != model.HistoryAttempts || a.Truth(tID, v) != 0 {
				t.Fatal("unexpected historical coverage or effect")
			}
		}
	}
	act := model.Action{Tests: []int{1, 2}, E: 0}
	fresh := a.Run(act)
	if !reflect.DeepEqual(fresh, b.Run(act)) || !reflect.DeepEqual(a.History(), h) || fresh.ID <= len(h) {
		t.Fatal("history and diagnostic streams must be isolated and deterministic")
	}
}

func TestActionSetDoesNotChangePotentialOutcomes(t *testing.T) {
	c := example()
	c.Tests[1].Base = 0.3
	s := model.Scenario{Kind: "mixed", Shift: 0.2, Affected: []int{1}}
	a, b := New(c, s, 72), New(c, s, 72)
	for i := 0; i < 40; i++ {
		a.Run(model.Action{E: 1, Tests: []int{0}})
		small := a.Run(model.Action{E: 0, Tests: []int{1}})
		full := b.Run(model.Action{E: 0, Tests: []int{2, 1, 0}})
		for j, o := range small.Observations {
			match := full.Observations[2+j]
			if o.Failure != match.Failure || o.Version != match.Version || o.T != match.T {
				t.Fatal("test outcomes changed with selected subset or another environment's clock")
			}
		}
	}
}

func TestStressScenarios(t *testing.T) {
	c := example()
	c.Envs[0].Shock = 1
	act := model.Action{E: 0, Tests: []int{0}}
	order := New(c, model.Scenario{Kind: "order"}, 31)
	drift := New(c, model.Scenario{Kind: "drift"}, 31)
	var second [2]int
	for i := 0; i < 128; i++ {
		o := order.Run(act).Observations
		if o[0].Failure || !o[1].Failure {
			t.Fatal("with a certain nuisance and healthy tests only the second position should fail")
		}
		second[o[1].Version]++
		for _, d := range drift.Run(act).Observations {
			if d.Failure != ((i/16)%2 == 1) {
				t.Fatal("unexpected drift phase")
			}
		}
	}
	if second[0] == 0 || second[1] == 0 || order.Truth(0, 0) != 0 || drift.Truth(0, 0) != 0 {
		t.Fatal("stress scenarios should have a zero average version effect")
	}
}

func TestInitialPairedArchiveIsPreplannedAndDisjoint(t *testing.T) {
	c := example()
	chosen := []model.Cell{{T: 2, E: 0}, {T: 0, E: 0}, {T: 1, E: 1}}
	s := model.Scenario{Kind: "dependent", InitialPairs: 5, InitialCells: chosen}
	w := New(c, s, 3)
	ordinary := New(c, model.Scenario{Kind: "dependent"}, 3)
	bare := ordinary.History()
	h := w.History()
	if len(h) != len(bare)+2*len(chosen)*s.InitialPairs || !reflect.DeepEqual(bare, h[:len(bare)]) {
		t.Fatal("configuring a paired archive changed the independent historical log")
	}
	blocks := map[int]map[model.Cell]int{}
	for _, o := range h[len(bare):] {
		if o.Block <= len(bare) {
			t.Fatal("colliding archive ID")
		}
		if blocks[o.Block] == nil {
			blocks[o.Block] = map[model.Cell]int{}
		}
		k := model.Cell{T: o.T, E: o.E}
		bit := 1 << o.Version
		if blocks[o.Block][k]&bit != 0 {
			t.Fatal("duplicate version within block")
		}
		blocks[o.Block][k] |= bit
	}
	if len(blocks) != 2*s.InitialPairs {
		t.Fatal("expected one physical block per archived environment per pass")
	}
	counts := map[model.Cell]int{}
	for _, b := range blocks {
		for cell, mask := range b {
			if mask != 3 {
				t.Fatalf("missing version: %+v", cell)
			}
			counts[cell]++
		}
	}
	if len(counts) != len(chosen) {
		t.Fatal("unexpected complete cells in archive")
	}
	for _, cell := range chosen {
		if counts[cell] != s.InitialPairs {
			t.Fatalf("coverage %+v=%d", cell, counts[cell])
		}
	}
	act := model.Action{E: 0, Tests: []int{0, 1}}
	fresh, before := w.Run(act), ordinary.Run(act)
	if fresh.ID <= h[len(h)-1].Block {
		t.Fatal("fresh ID reused archive ID")
	}
	for i, obs := range fresh.Observations {
		previous := before.Observations[i]
		if obs.Failure != previous.Failure || obs.Version != previous.Version {
			t.Fatal("archive contaminated the fresh stream")
		}
	}
	full := New(c, model.Scenario{Kind: "null", InitialPairs: 2}, 3).History()
	if got := len(full) - len(bare); got != 2*2*len(c.Envs)*len(c.Tests) {
		t.Fatalf("default full archive has %d rows", got)
	}
}

func TestSameEnvironmentRerunHoldsNuisanceAndRedrawsIntrinsic(t *testing.T) {
	c := example()
	c.Envs[1].Shock = 1
	w := New(c, model.Scenario{Kind: "confounded"}, 3)
	if _, ok := w.RerunSame(0, 1); ok {
		t.Fatal("no history loaded")
	}
	w.History()
	if _, ok := w.RerunSame(0, 0); ok {
		t.Fatal("no new-version history in A")
	}
	for i := 0; i < 25; i++ {
		if fail, ok := w.RerunSame(0, 1); !ok || !fail {
			t.Fatal("held environmental failure disappeared")
		}
	}
	c.Tests[0].Base = 0.25
	w = New(c, model.Scenario{Kind: "null"}, 8)
	w.History()
	retryFailures := 0
	for i := 0; i < 2000; i++ {
		fail, ok := w.RerunSame(0, 0)
		if !ok {
			t.Fatal("missing new history")
		}
		if fail {
			retryFailures++
		}
	}
	if retryFailures < 420 || retryFailures > 580 {
		t.Fatalf("intrinsic event must be redrawn; failures %d", retryFailures)
	}
}

func TestSameEnvironmentUsesActualLastState(t *testing.T) {
	c := example()
	w := New(c, model.Scenario{Kind: "dependent", InitialPairs: 4, InitialCells: []model.Cell{{T: 1, E: 1}}}, 5)
	last := map[model.Cell]bool{}
	for _, o := range w.History() {
		if o.Version == 1 {
			last[model.Cell{T: o.T, E: o.E}] = o.Failure
		}
	}
	for cell, want := range last {
		for i := 0; i < 20; i++ {
			got, ok := w.RerunSame(cell.T, cell.E)
			if !ok || got != want {
				t.Fatalf("test %v: latest observed environmental state was %t, retry=%t", cell, want, got)
			}
		}
	}
}

func TestSerialReplicaStationarityPersistenceAndSharedGroups(t *testing.T) {
	c := example() // B has q=0.5; tests 0 and 1 share a replica group.
	s := model.Scenario{Kind: "serial", Persistence: 0.9}
	w := New(c, s, 830)
	const n = 60000
	var failures, switches [2]int
	var previous [2]bool
	disagree := 0
	for i := 0; i < n; i++ {
		rows := w.Run(model.Action{E: 1, Tests: []int{0, 1}}).Observations
		var pair [2]bool
		for _, o := range rows {
			if o.T == 0 {
				pair[o.Version] = o.Failure
			} else if pair[o.Version] != o.Failure {
				t.Fatal("one group/replica produced two different outcomes")
			}
		}
		for v := 0; v < 2; v++ {
			if pair[v] {
				failures[v]++
			}
			if i > 0 && pair[v] != previous[v] {
				switches[v]++
			}
		}
		if pair[0] != pair[1] {
			disagree++
		}
		previous = pair
	}
	for v := 0; v < 2; v++ {
		if rate := float64(failures[v]) / n; math.Abs(rate-0.5) > 0.035 {
			t.Fatalf("marginal for v%d = %f", v, rate)
		}
		// P(switch) = (1-rho)*2*q*(1-q) = 0.05. An IID chain would give 0.5.
		if rate := float64(switches[v]) / (n - 1); math.Abs(rate-0.05) > 0.01 {
			t.Fatalf("switch rate v%d = %f", v, rate)
		}
	}
	if math.Abs(float64(disagree)/n-0.5) > 0.035 || w.Truth(0, 1) != 0 {
		t.Fatal("replicas must have independent stationary states and a zero true marginal effect")
	}
}

func TestSerialUpdatesUnselectedGroupsAndHoldsLatestReplica(t *testing.T) {
	c := example()
	s := model.Scenario{Kind: "serial", Persistence: 0.85, InitialPairs: 8}
	a, b := New(c, s, 737), New(c, s, 737)
	for i := 0; i < 200; i++ {
		solo := 0
		if i%9 == 0 {
			solo = 2
		}
		partial := a.Run(model.Action{E: 1, Tests: []int{solo}}).Observations
		full := b.Run(model.Action{E: 1, Tests: []int{0, 2}}).Observations
		for _, obs := range full {
			if obs.T == solo {
				for _, p := range partial {
					if p.Version == obs.Version && p.Failure != obs.Failure {
						t.Fatal("latent replica stopped advancing while unselected")
					}
				}
			}
		}
	}
	last := map[model.Cell]bool{}
	for _, o := range a.History() {
		if o.Version == 1 {
			last[model.Cell{T: o.T, E: o.E}] = o.Failure
		}
	}
	for cell, want := range last {
		for i := 0; i < 8; i++ {
			fail, ok := a.RerunSame(cell.T, cell.E)
			if !ok || fail != want {
				t.Fatal("same-environment rerun changed the archived replica state")
			}
		}
	}
}

func TestPollutingPredecessorOrderInEachVersion(t *testing.T) {
	c := example()
	c.Envs[0].Shock = 1
	w := New(c, model.Scenario{Kind: "test_order"}, 1)
	var failure [2]int
	diff := 0
	const n = 5000
	for i := 0; i < n; i++ {
		rows := w.Run(model.Action{E: 0, Tests: []int{0, 1}}).Observations
		var pair [2]bool
		for _, o := range rows {
			if o.T == 0 {
				pair[o.Version] = o.Failure
				if o.Failure {
					failure[o.Version]++
				}
			} else if pair[o.Version] != o.Failure {
				t.Fatal("victims in same fixture saw different predecessor state")
			}
		}
		if pair[0] != pair[1] {
			diff++
		}
	}
	for v := 0; v < 2; v++ {
		if math.Abs(float64(failure[v])/n-0.5) > 0.04 {
			t.Fatalf("v%d has wrong probability of polluter before victim", v)
		}
	}
	if math.Abs(float64(diff)/n-0.5) > 0.04 || w.Truth(0, 0) != 0 {
		t.Fatal("suite orders should vary independently between versions while preserving zero effect")
	}
	c.Envs[0].Shock = 0
	w = New(c, model.Scenario{Kind: "test_order"}, 2)
	for i := 0; i < 40; i++ {
		for _, o := range w.Run(model.Action{E: 0, Tests: []int{0, 1}}).Observations {
			if o.Failure {
				t.Fatal("healthy fixture without intrinsic faults cannot fail")
			}
		}
	}
}
