package model

import (
	"math"
	"testing"
)

func validConfig() Config {
	return Config{
		Tests:     []Test{{Name: "api", Group: "db", Cost: 2, Base: 0.05}, {Name: "worker", Group: "db", Cost: 3}},
		Envs:      []Env{{Name: "A", Setup: 7, Shock: 0.2}},
		Scenarios: []Scenario{{Name: "mixed-1", Kind: "mixed", Shift: 0.2, Affected: []int{0}}},
		Looks:     []int{1, 4}, Alpha: 0.05, Epsilon: 0.05, Budget: 40, Repetitions: 1, Seed: 9,
	}
}

func TestCostChargesSharedSetupOnce(t *testing.T) {
	c := validConfig()
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	if got := c.Cost(Action{E: 0, Tests: []int{0, 1}}); got != 7+2*(2+3) {
		t.Fatalf("grouped cost = %d", got)
	}
}

func TestDesignIsIndependentAndRedacted(t *testing.T) {
	c := validConfig()
	d := c.Design()
	if d.Seed != 0 || d.Scenarios != nil || d.Tests[0].Base != 0 || d.Envs[0].Shock != 0 {
		t.Fatal("design disclosed scenario truth")
	}
	d.Tests[0].Cost = 100
	d.Envs[0].Setup = 200
	d.Looks[0] = 100
	if c.Tests[0].Cost != 2 || c.Envs[0].Setup != 7 || c.Looks[0] != 1 || c.Tests[0].Base != 0.05 {
		t.Fatal("design mutated original configuration")
	}
}

func TestInvalidParameters(t *testing.T) {
	changes := map[string]func(*Config){
		"duplicate tests":        func(c *Config) { c.Tests[1].Name = "api" },
		"nonprobability":         func(c *Config) { c.Envs[0].Shock = math.NaN() },
		"empty family":           func(c *Config) { c.Looks = nil },
		"invalid looks":          func(c *Config) { c.Looks[1] = 1 },
		"invalid alpha":          func(c *Config) { c.Alpha = 1 },
		"negative budget":        func(c *Config) { c.Budget = -1 },
		"cost overflow":          func(c *Config) { c.Tests[0].Cost = int(^uint(0) >> 1) },
		"wrong kind":             func(c *Config) { c.Scenarios[0].Kind = "noise" },
		"repeated effect":        func(c *Config) { c.Scenarios[0].Affected = []int{1, 1} },
		"infeasible probability": func(c *Config) { c.Scenarios[0].Shift = 0.98 },
		"confounding impossible": func(c *Config) { c.Scenarios = []Scenario{{Name: "a", Kind: "confounded"}} },
		"irrelevant parameter":   func(c *Config) { c.Scenarios[0].Kind = "null" },
	}
	for name, change := range changes {
		t.Run(name, func(t *testing.T) {
			c := validConfig()
			change(&c)
			if err := c.Validate(); err == nil {
				t.Fatal("expected validation error")
			}
		})
	}
}

func TestInitialArchiveValidation(t *testing.T) {
	c := validConfig()
	valid := []Scenario{
		{Name: "full", Kind: "null", InitialPairs: 1},
		{Name: "partial", Kind: "null", InitialPairs: 5, InitialCells: []Cell{{T: 1, E: 0}}},
	}
	for _, s := range valid {
		c.Scenarios = []Scenario{s}
		if err := c.Validate(); err != nil {
			t.Fatal(err)
		}
	}
	invalid := []Scenario{
		{Name: "null", Kind: "null", InitialPairs: -1},
		{Name: "null", Kind: "null", InitialCells: []Cell{{}}},
		{Name: "null", Kind: "null", InitialPairs: 1, InitialCells: []Cell{{E: 1}}},
		{Name: "null", Kind: "null", InitialPairs: 1, InitialCells: []Cell{{}, {}}},
		{Name: "null", Kind: "confounded", InitialPairs: 1},
		{Name: "null", Kind: "null", InitialPairs: int(^uint(0) >> 1)},
	}
	for _, s := range invalid {
		c.Scenarios = []Scenario{s}
		if err := c.Validate(); err == nil {
			t.Fatalf("accepted invalid archive %+v", s)
		}
	}
}

func TestSerialPersistenceValidation(t *testing.T) {
	c := validConfig()
	for _, rho := range []float64{-0.1, 0, 0.9, 1, 1.01, math.NaN()} {
		c.Scenarios = []Scenario{{Name: "serial", Kind: "serial", Persistence: rho}}
		if (c.Validate() == nil) != (rho >= 0 && rho <= 1) {
			t.Fatalf("invalid validation result for rho %g", rho)
		}
	}
	c.Scenarios = []Scenario{{Name: "baseline", Kind: "null", Persistence: 0.8}}
	if c.Validate() == nil {
		t.Fatal("accepted nonzero persistence for independent baseline")
	}
	c.Scenarios = []Scenario{{Name: "suite-order", Kind: "test_order"}}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
}
