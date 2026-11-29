// Package exact evaluates a two-test instance by exact enumeration of all
// admissible actions and observations. Unlike the online planner, the optimal
// benchmark knows the joint distribution, but never observes future draws.
package exact

import (
	"fmt"
	"math"
	"math/bits"
	"sort"

	"github.com/n0en0o/nir/internal/diagnosis"
	"github.com/n0en0o/nir/internal/model"
)

type Outcome struct {
	D           [2]int  `json:"d"`
	Probability float64 `json:"probability"`
}

type Config struct {
	Alpha    float64   `json:"alpha"`
	Epsilon  float64   `json:"epsilon"`
	Looks    []int     `json:"looks"`
	Budget   int       `json:"budget"`
	Setup    int       `json:"setup"`
	Costs    [2]int    `json:"costs"`    // Cost of one version, for each test.
	Outcomes []Outcome `json:"outcomes"` // Distribution of paired differences per fresh block.
}

type PolicyValue struct {
	ExpectedDecisions float64 `json:"expected_decisions"`
	ExpectedCost      float64 `json:"expected_cost"`
}

type Report struct {
	Optimal        PolicyValue `json:"optimal"`
	Proposed       PolicyValue `json:"proposed"`
	OptimalStates  int         `json:"optimal_states"`
	ProposedStates int         `json:"proposed_states"`
}

const maxStates = 250_000
const maxLastLook = 64

// Use the very same costs, test IDs, checkpoint multiplicity and threshold
// convention as the simulation. A group contains both available tests.
func configuration(c Config) (model.Config, error) {
	m := model.Config{
		Tests:     []model.Test{{Name: "test-0", Group: "g", Cost: c.Costs[0]}, {Name: "test-1", Group: "g", Cost: c.Costs[1]}},
		Envs:      []model.Env{{Name: "env", Setup: c.Setup}},
		Scenarios: []model.Scenario{{Name: "validation", Kind: "null"}},
		Looks:     c.Looks, Budget: c.Budget, Alpha: c.Alpha, Epsilon: c.Epsilon, Repetitions: 1,
	}
	if err := m.Validate(); err != nil {
		return model.Config{}, err
	}
	if c.Looks[len(c.Looks)-1] > maxLastLook {
		return model.Config{}, fmt.Errorf("exact benchmark supports final checkpoints up to %d", maxLastLook)
	}
	total := 0.0
	for _, v := range c.Outcomes {
		if v.Probability < 0 || v.Probability > 1 || math.IsNaN(v.Probability) {
			return model.Config{}, fmt.Errorf("invalid outcome probability")
		}
		for _, d := range v.D {
			if d < -1 || d > 1 {
				return model.Config{}, fmt.Errorf("difference must be -1, 0 or 1")
			}
		}
		total += v.Probability
	}
	if math.Abs(total-1) > 1e-12 {
		return model.Config{}, fmt.Errorf("outcome probabilities must sum to 1 (got %.16g)", total)
	}
	return m, nil
}

// A decided cell stays locked. Growth and exclusion may be merged because the
// objective values both equally and the block law is fixed and known.
type state struct {
	remaining int
	n, sum    [2]int
	decided   uint8
}

type solver struct {
	cfg      model.Config
	actions  [4]model.Action // selector bitmask, 1 = first, 2 = second, 3 = both
	costs    [4]int
	outcomes [4][]Outcome
	memo     map[state]PolicyValue
	proposed bool
}

// project removes all information about unselected tests before conditioning;
// common-state correlations are preserved when both tests are executed.
func project(input []Outcome, mask int) []Outcome {
	var p [3][3]float64
	total := 0.0
	for _, v := range input {
		d := v.D
		for t := 0; t < 2; t++ {
			if mask&(1<<t) == 0 {
				d[t] = 0
			}
		}
		p[d[0]+1][d[1]+1] += v.Probability
		total += v.Probability
	}
	var out []Outcome
	for i, row := range p {
		for j, w := range row {
			if w > 0 {
				out = append(out, Outcome{D: [2]int{i - 1, j - 1}, Probability: w / total})
			}
		}
	}
	return out
}

func (s *solver) nextLook(n int) int {
	k := sort.SearchInts(s.cfg.Looks, n+1)
	if k == len(s.cfg.Looks) {
		return 0
	}
	return s.cfg.Looks[k]
}

func (s *solver) child(z state, mask int, d [2]int) state {
	z.remaining -= s.costs[mask]
	for _, t := range s.actions[mask].Tests {
		z.n[t]++
		z.sum[t] += d[t]
		k := sort.SearchInts(s.cfg.Looks, z.n[t])
		if k < len(s.cfg.Looks) && s.cfg.Looks[k] == z.n[t] {
			_, lo, hi := diagnosis.Interval(s.cfg, z.n[t], z.sum[t])
			if diagnosis.Classify(lo, hi, s.cfg.Epsilon) != diagnosis.Undecided {
				z.decided |= 1 << t
			}
		}
	}
	return z
}

func (s *solver) online(z state) int {
	r := make([]diagnosis.Result, 2)
	for t := range r {
		r[t] = diagnosis.Result{Cell: model.Cell{T: t, E: 0}, N: z.n[t], Decision: diagnosis.Undecided}
		if z.decided&(1<<t) != 0 {
			r[t].Decision = diagnosis.Growth
		} // Grouped planner only asks whether a decision exists.
	}
	a, ok := diagnosis.Next(s.cfg, r, z.remaining, "proposed")
	if !ok {
		return 0
	}
	mask := 0
	for _, t := range a.Tests {
		mask |= 1 << t
	}
	return mask
}

func (s *solver) value(z state) (PolicyValue, error) {
	if cached, ok := s.memo[z]; ok {
		return cached, nil
	}
	best := PolicyValue{}
	active := 0
	for t := 0; t < 2; t++ {
		if z.decided&(1<<t) != 0 {
			continue
		}
		n := s.nextLook(z.n[t])
		if n > 0 && n-z.n[t] <= z.remaining/s.costs[1<<t] {
			active |= 1 << t
		}
	}
	if active == 0 {
		return best, nil
	}
	if len(s.memo) >= maxStates {
		return PolicyValue{}, fmt.Errorf("exact benchmark exceeded %d states; reduce budget or looks", maxStates)
	}
	s.memo[z] = best
	onlineMask := 0
	if s.proposed {
		onlineMask = s.online(z)
		if onlineMask == 0 {
			return best, nil
		}
	}
	for mask := 1; mask <= 3; mask++ {
		if mask&active != mask || s.costs[mask] > z.remaining || s.proposed && mask != onlineMask {
			continue
		}
		v := PolicyValue{ExpectedCost: float64(s.costs[mask])}
		for _, o := range s.outcomes[mask] {
			next := s.child(z, mask, o.D)
			child, err := s.value(next)
			if err != nil {
				return PolicyValue{}, err
			}
			newDecisions := bits.OnesCount8(next.decided &^ z.decided)
			v.ExpectedDecisions += o.Probability * (float64(newDecisions) + child.ExpectedDecisions)
			v.ExpectedCost += o.Probability * child.ExpectedCost
		}
		// Every path respects the hard cap. A weighted sum of legal costs
		// can exceed it by one floating-point rounding unit.
		v.ExpectedCost = math.Min(v.ExpectedCost, float64(z.remaining))
		// For the oracle, stopping immediately is a valid zero-cost option.
		// For the online planner, use exactly its selected action.
		if s.proposed || v.ExpectedDecisions > best.ExpectedDecisions || v.ExpectedDecisions == best.ExpectedDecisions && v.ExpectedCost < best.ExpectedCost {
			best = v
		}
	}
	s.memo[z] = best
	return best, nil
}

// Solve computes policy expectations by finite-state dynamic programming.
// Expectations are evaluated in floating point; no Monte Carlo trials are used.
func Solve(c Config) (Report, error) {
	cfg, err := configuration(c)
	if err != nil {
		return Report{}, err
	}
	s := solver{cfg: cfg, memo: make(map[state]PolicyValue)}
	for mask := 1; mask <= 3; mask++ {
		for t := 0; t < 2; t++ {
			if mask&(1<<t) != 0 {
				s.actions[mask].Tests = append(s.actions[mask].Tests, t)
			}
		}
		s.costs[mask] = cfg.Cost(s.actions[mask])
		s.outcomes[mask] = project(c.Outcomes, mask)
	}
	start := state{remaining: c.Budget}
	opt, err := s.value(start)
	if err != nil {
		return Report{}, err
	}
	report := Report{Optimal: opt, OptimalStates: len(s.memo)}
	s.proposed = true
	s.memo = make(map[state]PolicyValue)
	report.Proposed, err = s.value(start)
	if err != nil {
		return Report{}, err
	}
	report.ProposedStates = len(s.memo)
	return report, nil
}
