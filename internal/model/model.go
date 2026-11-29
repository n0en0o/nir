// Package model defines the protocol shared by the simulator and the diagnostic methods.
package model

import (
	"fmt"
	"math"
	"strings"
)

const (
	HistoryAttempts = 16
	TestRevision    = "suite-v1"
	Fixture         = "fixture-v1"
	ResetState      = "reset-v1"
)

type Config struct {
	Tests       []Test     `json:"tests"`
	Envs        []Env      `json:"environments"`
	Scenarios   []Scenario `json:"scenarios"`
	Looks       []int      `json:"looks"`
	Alpha       float64    `json:"alpha"`
	Epsilon     float64    `json:"epsilon"`
	Budget      int        `json:"budget"`
	Repetitions int        `json:"repetitions"`
	Seed        int64      `json:"seed"`
}

type Test struct {
	Name  string  `json:"name"`
	Group string  `json:"group"`
	Cost  int     `json:"cost"` // Cost of one execution of one version.
	Base  float64 `json:"base"` // Intrinsic failure probability with a healthy dependency.
}

type Env struct {
	Name  string  `json:"name"`
	Setup int     `json:"setup"`
	Shock float64 `json:"shock"`
}

type Scenario struct {
	Name         string  `json:"name"`
	Kind         string  `json:"kind"`
	Shift        float64 `json:"shift"`
	Affected     []int   `json:"affected"` // Zero-based test indices with increased intrinsic failure.
	Persistence  float64 `json:"persistence,omitempty"`
	InitialPairs int     `json:"initial_pairs,omitempty"`
	InitialCells []Cell  `json:"initial_cells,omitempty"`
}

type Cell struct {
	T int `json:"test"`
	E int `json:"environment"`
}

// Action starts one fresh environment and checks both versions of every selected test.
type Action struct {
	E     int
	Tests []int
}

type Observation struct {
	T, E, Version, Block  int
	Revision, Data, State string // Test revision, input fixture and reset-state signature.
	Failure               bool
}

type Block struct {
	ID, E        int
	Observations []Observation
}

type Pair struct {
	Cell Cell
	D    int // Failure indicator of the new version minus that of the old version.
}

// Cost applies to actions with valid, distinct test indices and a validated Config.
func (c Config) Cost(a Action) int {
	cost := c.Envs[a.E].Setup
	for _, t := range a.Tests {
		cost += 2 * c.Tests[t].Cost
	}
	return cost
}

func probability(p float64) bool {
	return p >= 0 && p <= 1 && !math.IsNaN(p)
}

func uniqueName(names map[string]bool, name string) bool {
	if strings.TrimSpace(name) == "" || names[name] {
		return false
	}
	names[name] = true
	return true
}

// Validate checks the inputs shared by all strategies, including bounds required by
// integer indexing, history block IDs and the cost of the largest possible action.
func (c Config) Validate() error {
	if len(c.Tests) == 0 || len(c.Envs) == 0 || len(c.Scenarios) == 0 || len(c.Looks) == 0 {
		return fmt.Errorf("tests, environments, scenarios and looks must all be nonempty")
	}
	if !(c.Alpha > 0 && c.Alpha < 1) || !probability(c.Epsilon) {
		return fmt.Errorf("require 0 < alpha < 1 and 0 <= epsilon <= 1")
	}
	if c.Budget < 0 || c.Repetitions < 1 {
		return fmt.Errorf("budget must be nonnegative and repetitions positive")
	}
	prev := 0
	for _, look := range c.Looks {
		if look <= prev {
			return fmt.Errorf("looks must be positive and strictly increasing")
		}
		prev = look
	}
	const maxInt = int(^uint(0) >> 1)
	if len(c.Tests) > maxInt/len(c.Envs) {
		return fmt.Errorf("too many test/environment combinations")
	}
	cells := len(c.Tests) * len(c.Envs)
	if cells > (maxInt-c.Budget)/(2*HistoryAttempts) || cells > maxInt/len(c.Looks) {
		return fmt.Errorf("configuration exceeds the supported block-ID or checkpoint range")
	}
	names := map[string]bool{}
	pairCost := 0
	for i, t := range c.Tests {
		if !uniqueName(names, t.Name) || strings.TrimSpace(t.Group) == "" || !probability(t.Base) || t.Cost <= 0 {
			return fmt.Errorf("invalid test %d: require a unique name, group, positive cost and base in [0,1]", i)
		}
		if t.Cost > (maxInt-pairCost)/2 {
			return fmt.Errorf("test execution costs overflow")
		}
		pairCost += 2 * t.Cost
	}
	names = map[string]bool{}
	for i, e := range c.Envs {
		if !uniqueName(names, e.Name) || !probability(e.Shock) || e.Setup < 0 || e.Setup > maxInt-pairCost {
			return fmt.Errorf("invalid environment %d: check name, shock and setup cost", i)
		}
	}
	names = map[string]bool{}
	for _, s := range c.Scenarios {
		if !uniqueName(names, s.Name) {
			return fmt.Errorf("empty or duplicate scenario name %q", s.Name)
		}
		if err := c.validateArchive(s); err != nil {
			return fmt.Errorf("scenario %q: %w", s.Name, err)
		}
		if err := c.validateScenario(s); err != nil {
			return fmt.Errorf("scenario %q: %w", s.Name, err)
		}
	}
	return nil
}

// An initial archive is a fixed design. Its choice of cells and number of
// pairs must be independent of observed failures. All policy arms see it.
func (c Config) validateArchive(s Scenario) error {
	if s.InitialPairs < 0 || (s.InitialPairs == 0 && len(s.InitialCells) != 0) {
		return fmt.Errorf("initial_pairs must be nonnegative and positive when initial_cells are supplied")
	}
	if s.InitialPairs == 0 {
		return nil
	}
	if s.Kind == "confounded" {
		return fmt.Errorf("fully confounded history cannot include initial paired blocks")
	}
	cells := len(c.Tests) * len(c.Envs)
	selected, usedEnvs := cells, len(c.Envs)
	if len(s.InitialCells) > 0 {
		seen, envs := map[Cell]bool{}, map[int]bool{}
		for _, cell := range s.InitialCells {
			if cell.T < 0 || cell.E < 0 || cell.T >= len(c.Tests) || cell.E >= len(c.Envs) || seen[cell] {
				return fmt.Errorf("invalid or repeated initial cell %+v", cell)
			}
			seen[cell], envs[cell.E] = true, true
		}
		selected, usedEnvs = len(seen), len(envs)
	}
	const maxInt = int(^uint(0) >> 1)
	singles := 2 * HistoryAttempts * cells
	if s.InitialPairs > (maxInt-singles)/(2*selected) || s.InitialPairs > (maxInt-singles-c.Budget)/usedEnvs {
		return fmt.Errorf("initial archive exceeds supported observation or block-ID range")
	}
	return nil
}

func (c Config) validateScenario(s Scenario) error {
	if !probability(s.Persistence) || (s.Kind != "serial" && s.Persistence != 0) {
		return fmt.Errorf("persistence must be in [0,1] and is supported only in serial")
	}
	switch s.Kind {
	case "confounded":
		if len(c.Envs) < 2 {
			return fmt.Errorf("confounded history requires two environments")
		}
	case "null", "environment", "dependent", "order", "drift", "serial", "test_order":
	case "regression", "rare", "mixed":
		if !probability(s.Shift) || s.Shift <= 0 || len(s.Affected) == 0 {
			return fmt.Errorf("require positive shift and at least one affected test")
		}
		seen := map[int]bool{}
		for _, i := range s.Affected {
			if i < 0 || i >= len(c.Tests) || seen[i] {
				return fmt.Errorf("invalid or repeated affected index %d", i)
			}
			if c.Tests[i].Base+s.Shift > 1 {
				return fmt.Errorf("base + shift exceeds 1 for test %d", i)
			}
			seen[i] = true
		}
		return nil
	default:
		return fmt.Errorf("unknown kind %q", s.Kind)
	}
	if s.Shift != 0 || len(s.Affected) > 0 {
		return fmt.Errorf("kind %s models no version effect; use zero shift and no affected tests", s.Kind)
	}
	return nil
}

// Design returns a separate configuration containing only fields that may be
// disclosed to diagnostic strategies. Ground truth and random seeds stay in the
// experiment harness. All remaining slices are copies.
func (c Config) Design() Config {
	d := c
	d.Tests = append([]Test(nil), c.Tests...)
	for i := range d.Tests {
		d.Tests[i].Base = 0
	}
	d.Envs = append([]Env(nil), c.Envs...)
	for i := range d.Envs {
		d.Envs[i].Shock = 0
	}
	d.Looks = append([]int(nil), c.Looks...)
	d.Seed = 0
	d.Scenarios = nil
	return d
}
