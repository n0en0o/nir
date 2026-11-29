package exact

import (
	"math"
	"testing"
)

func instance() Config {
	return Config{Alpha: .05, Epsilon: .1, Looks: []int{12}, Budget: 36, Setup: 1, Costs: [2]int{1, 1},
		Outcomes: []Outcome{{[2]int{0, 0}, .01}, {[2]int{0, 1}, .19}, {[2]int{1, 0}, .04}, {[2]int{1, 1}, .76}}}
}

func near(a, b float64) bool { return math.Abs(a-b) < 1e-10 }

func TestKnownSolution(t *testing.T) {
	c := instance()
	r, err := Solve(c)
	if err != nil {
		t.Fatal(err)
	}
	// Twelve solo samples spend the entire budget. A single zero makes a
	// decision impossible. The oracle then stops; the online rule continues.
	if !near(r.Optimal.ExpectedDecisions, math.Pow(.95, 12)) || !near(r.Proposed.ExpectedDecisions, math.Pow(.8, 12)) {
		t.Fatalf("wrong solution %+v", r)
	}
	if !near(r.Proposed.ExpectedCost, 36) || !near(r.Optimal.ExpectedCost, 3*(1-math.Pow(.95, 12))/(1-.95)) {
		t.Fatalf("wrong cost %+v", r)
	}
}

func TestGroupedAction(t *testing.T) {
	c := instance()
	c.Outcomes = []Outcome{{D: [2]int{1, 1}, Probability: 1}}
	c.Budget = 60 // exactly 12 shared blocks
	r, err := Solve(c)
	if err != nil {
		t.Fatal(err)
	}
	if r.Optimal.ExpectedDecisions != 2 || r.Optimal.ExpectedCost != 60 {
		t.Fatalf("sharing should settle both tests: %+v", r)
	}
	if r.Proposed.ExpectedDecisions != 2 || r.Proposed.ExpectedCost != 60 {
		t.Fatalf("online policy should buy paired groups: %+v", r)
	}
}

func TestOutcomesMarginalizedAndValidated(t *testing.T) {
	c := instance()
	p := project(c.Outcomes, 1)
	if len(p) != 2 || p[0].D != [2]int{0, 0} || !near(p[0].Probability, .2) || p[1].D != [2]int{1, 0} || !near(p[1].Probability, .8) {
		t.Fatalf("bad marginal %+v", p)
	}
	c.Outcomes[0].Probability = .3
	if _, err := Solve(c); err == nil {
		t.Fatal("accepted bad joint distribution")
	}
	c = instance()
	c.Budget = 35
	r, err := Solve(c)
	if err != nil || r.Optimal.ExpectedDecisions != 0 || r.Proposed.ExpectedCost != 0 {
		t.Fatalf("unreachable with B=35: %+v %v", r, err)
	}
}
