package experiment

import (
	"bytes"
	"encoding/csv"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/n0en0o/nir/internal/diagnosis"
	"github.com/n0en0o/nir/internal/generator"
	"github.com/n0en0o/nir/internal/model"
)

func testDesign() model.Config {
	return model.Config{
		Tests:     []model.Test{{Name: "checkout", Group: "db", Cost: 1, Base: 0}},
		Envs:      []model.Env{{Name: "normal", Setup: 2, Shock: 0}, {Name: "slow", Setup: 2, Shock: 0.3}},
		Scenarios: []model.Scenario{{Name: "confounded", Kind: "confounded"}},
		Looks:     []int{20, 40}, Alpha: 0.05, Epsilon: 0.1, Budget: 240, Repetitions: 3, Seed: 55,
	}
}

type predictablyFailing struct{ calls [2]int }

func (w *predictablyFailing) RerunSame(t, e int) (bool, bool) { w.calls[1]++; return false, true }

func (w *predictablyFailing) Single(t, e, v int) bool {
	w.calls[v]++
	return v == 1
}

func TestIndependentLaunchCostsAndIncompleteCheckpoints(t *testing.T) {
	cfg := testDesign()
	cfg.Envs = cfg.Envs[:1]
	w := new(predictablyFailing)
	out := runUnpaired(cfg, w, nil)
	r := out.results[0]
	if out.cost != 120 || out.singles != 40 || out.blocks != 0 || w.calls != [2]int{20, 20} || r.Estimate != 1 || r.Decision != "growth" {
		t.Fatalf("unpaired outcome %+v, calls %v", out, w.calls)
	}
	cfg.Budget = 119
	w = new(predictablyFailing)
	out = runUnpaired(cfg, w, nil)
	if out.singles != 0 || out.results[0].At != 0 || out.results[0].Decision != "undecided" {
		t.Fatalf("unaffordable look led to launches or a decision: %+v", out)
	}
}

func TestRerunUsesLastNewResultAndRequiresThreeFailures(t *testing.T) {
	cfg := testDesign()
	h := []model.Observation{{T: 0, E: 0, Version: 1, Failure: true}, {T: 0, E: 0, Version: 1, Failure: false},
		{T: 0, E: 1, Version: 1, Failure: true}, {T: 0, E: 1, Version: 0, Failure: false}}
	w := new(predictablyFailing)
	out := runRerun(cfg, w, h, true)
	if out.cost != 9 || out.singles != 3 || out.results[0].Decision != "undecided" || out.results[1].Decision != "growth" || out.results[1].At != 0 {
		t.Fatalf("bad rerun outcome %+v", out)
	}
	same := runRerun(cfg, w, h, false)
	if same.results[1].Decision != "excluded" || same.cost != 1 || same.setups != 0 || out.setups != 3 {
		t.Fatalf("environment reset policy not respected: same %+v fresh %+v", same, out)
	}
	cfg.Budget = 6
	out = runRerun(cfg, w, h, true)
	if out.results[1].Decision != "undecided" || out.singles != 2 {
		t.Fatalf("unfinished triple produced a label: %+v", out)
	}
}

func TestFamilyAndCellDenominators(t *testing.T) {
	var c counts
	c.add(diagnosis.Result{Decision: "growth", At: 5, Lower: 0.3, Upper: 1}, 0.1, 0.1)
	c.add(diagnosis.Result{Decision: "undecided", At: 5, Lower: -1, Upper: 1}, 0.3, 0.1)
	c.add(diagnosis.Result{Decision: "excluded"}, 0.5, 0.1)
	var a aggregate
	a.record(c, outcome{}, 1)
	if c.negative != 1 || c.positive != 2 || c.falseGrowth != 1 || c.falseClear != 1 ||
		c.unknownPos != 1 || c.covered != 1 || c.issued != 2 || a.withError != 1 {
		t.Fatalf("incorrect classification %+v aggregate %+v", c, a)
	}
	if rate(0, 0) != "NA" {
		t.Fatal("empty denominator reported an observed rate")
	}
}

func TestSeedAndBudgetAcrossAllMethods(t *testing.T) {
	cfg := testDesign()
	dir := t.TempDir()
	if err := Run(cfg, dir); err != nil {
		t.Fatal(err)
	}
	want := map[string][]byte{}
	for _, table := range tables {
		if table.name == "timing.csv" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, table.name))
		if err != nil {
			t.Fatal(err)
		}
		want[table.name] = data
	}
	rows, err := csv.NewReader(bytes.NewReader(want["runs.csv"])).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 1+cfg.Repetitions*len(methods) {
		t.Fatalf("run rows %d", len(rows))
	}
	repSeeds := map[string]string{}
	for _, row := range rows[1:] {
		rep, seed := row[2], row[3]
		if existing, ok := repSeeds[rep]; ok && existing != seed {
			t.Fatal("seed differs across methods within replicate")
		}
		repSeeds[rep] = seed
		n, err := strconv.Atoi(row[4])
		if err != nil || n > cfg.Budget || n < 0 {
			t.Fatalf("bad cost %q", row[4])
		}
	}
	h, err := csv.NewReader(bytes.NewReader(want["history.csv"])).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if h[1][8] != "NA" || h[2][8] != "NA" || h[3][2] != "pooled" || h[3][8] == "NA" {
		t.Fatalf("missing observations or pooled scope mishandled: %v", h)
	}
	if err := Run(cfg, dir); err != nil {
		t.Fatal(err)
	}
	for name, expected := range want {
		got, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil || !bytes.Equal(got, expected) {
			t.Errorf("unstable %s: %v", name, err)
		}
	}
}

func TestPublishingFailureRestoresPreviousGeneration(t *testing.T) {
	dir := t.TempDir()
	stage := t.TempDir()
	for _, name := range []string{"a", "b"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("previous"), 0644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(stage, "a"), []byte("new"), 0644); err != nil {
		t.Fatal(err)
	}
	// The second staged report is missing. Its backup and the first report must be restored.
	if err := publish(dir, stage, []string{"a", "b"}); err == nil {
		t.Fatal("expected publish failure")
	}
	for _, name := range []string{"a", "b"} {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil || string(b) != "previous" {
			t.Fatalf("%s lost: %q %v", name, b, err)
		}
	}
}

// A numerical cross-check of the distribution used to score every method, including
// joint probabilities that cannot be verified from the marginal version effects.
func TestEmpiricalJointDistribution(t *testing.T) {
	cfg := testDesign()
	cfg.Envs = cfg.Envs[1:]
	cfg.Tests = []model.Test{{Name: "first", Group: "db", Cost: 1, Base: 0.2}, {Name: "second", Group: "db", Cost: 1, Base: 0.2}, {Name: "third", Group: "http", Cost: 1, Base: 0.2}}
	s := model.Scenario{Name: "shared dependency", Kind: "mixed", Shift: 0.4, Affected: []int{0}}
	cfg.Scenarios = []model.Scenario{s}
	w := generator.New(cfg, s, 123456)
	const samples = 40000
	var freq [5]float64
	for i := 0; i < samples; i++ {
		block := w.Run(model.Action{E: 0, Tests: []int{0, 1, 2}})
		var y [3][2]bool
		for _, obs := range block.Observations {
			y[obs.T][obs.Version] = obs.Failure
		}
		observed := []bool{y[0][0], y[0][1], y[0][0] && y[0][1], y[0][0] && y[1][0], y[0][0] && y[2][0]}
		for j, success := range observed {
			if success {
				freq[j]++
			}
		}
	}
	want := []float64{0.44, 0.72, 0.384, 0.328, 0.1936}
	for j, p := range want {
		freq[j] /= samples
		if math.Abs(freq[j]-p) > 0.015 {
			t.Errorf("joint check %d: target %f, measured %f", j, p, freq[j])
		}
	}
	t.Logf("old,new,old&new,shared test pair,independent test pair: %.5v", freq)
}

func TestUsableHistoricalPairsCanDecideAtZeroAdditionalCost(t *testing.T) {
	cfg := testDesign()
	cfg.Repetitions, cfg.Budget = 1, 0
	cfg.Scenarios = []model.Scenario{{Name: "partial", Kind: "regression", Affected: []int{0}, Shift: 1,
		InitialPairs: 20, InitialCells: []model.Cell{{T: 0, E: 1}}}}
	dir := t.TempDir()
	if err := Run(cfg, dir); err != nil {
		t.Fatal(err)
	}
	read := func(name string) [][]string {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		rows, err := csv.NewReader(bytes.NewReader(data)).ReadAll()
		if err != nil {
			t.Fatal(err)
		}
		return rows
	}
	h := read("history.csv")
	if h[1][9] != "0" || h[2][9] != "20" || h[3][9] != "20" {
		t.Fatalf("incorrect archival counts: %v", h)
	}
	c := read("example_cells.csv")
	if c[1][1] != "proposed" || c[1][6] != "undecided" || c[2][6] != "growth" || c[2][7] != "20" {
		t.Fatalf("archival data not applied: %v", c[:3])
	}
}

func historicalSingle(block, e, version int, failed bool) model.Observation {
	return model.Observation{T: 0, E: e, Version: version, Block: block, Revision: model.TestRevision,
		Data: model.Fixture, State: model.ResetState, Failure: failed}
}

func TestIndependentArchiveAtZeroBudgetAndMetadataValidation(t *testing.T) {
	cfg := testDesign()
	cfg.Looks = []int{16}
	cfg.Budget = 0
	var h []model.Observation
	for k := 0; k < 16; k++ {
		h = append(h, historicalSingle(k*2+1, 0, 0, false), historicalSingle(k*2+2, 0, 1, true))
	}
	// Paired, reused across environments, unknown metadata and unassigned IDs are ineligible.
	h = append(h, historicalSingle(101, 0, 0, true), historicalSingle(101, 0, 1, false),
		historicalSingle(102, 0, 0, true), historicalSingle(102, 1, 1, false), historicalSingle(0, 0, 1, false))
	bad := historicalSingle(104, 0, 1, false)
	bad.Revision = "incompatible"
	h = append(h, bad)
	archive := standaloneArchive(cfg, h)
	a := archive[model.Cell{T: 0, E: 0}]
	if len(a[0]) != 16 || len(a[1]) != 16 || len(archive) != 1 {
		t.Fatalf("ineligible blocks reached archive: %+v", archive)
	}
	w := new(predictablyFailing)
	out := runUnpaired(cfg, w, archive)
	if out.cost != 0 || out.singles != 0 || out.results[0].N != 16 || out.results[0].Estimate != 1 ||
		out.results[0].Decision != "growth" || out.results[1].At != 0 || w.calls != [2]int{} {
		t.Fatalf("bad archival diagnosis %+v, requested %v", out, w.calls)
	}
}

func TestConfoundedArchiveNeedsOneFreshArmPerEnvironment(t *testing.T) {
	cfg := testDesign()
	cfg.Looks = []int{16}
	var h []model.Observation
	for k := 0; k < 16; k++ {
		h = append(h, historicalSingle(2*k+1, 0, 0, false), historicalSingle(2*k+2, 1, 1, true))
	}
	archive := standaloneArchive(cfg, h)
	cfg.Budget = 0
	w := new(predictablyFailing)
	out := runUnpaired(cfg, w, archive)
	if out.results[0].At != 0 || out.results[1].At != 0 {
		t.Fatal("cross-environment observations were pooled")
	}
	cfg.Budget = 16 * (cfg.Tests[0].Cost + cfg.Envs[0].Setup)
	out = runUnpaired(cfg, w, archive)
	if out.cost != cfg.Budget || out.setups != 16 || out.results[0].Decision != "growth" || out.results[1].At != 0 || w.calls != [2]int{0, 16} {
		t.Fatalf("wrong cost, allocation or decision: %+v calls %v", out, w.calls)
	}
}
