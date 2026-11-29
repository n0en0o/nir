package experiment

import (
	"math"
	"sort"
	"strconv"

	"github.com/n0en0o/nir/internal/diagnosis"
	"github.com/n0en0o/nir/internal/model"
)

type counts struct {
	positive, negative      int64
	falseGrowth, falseClear int64
	unknownPos, unknownNeg  int64
	covered, issued         int64
}

func (c *counts) add(result diagnosis.Result, truth, threshold float64) {
	if truth > threshold {
		c.positive++
		switch result.Decision {
		case "excluded":
			c.falseClear++
		case "undecided":
			c.unknownPos++
		}
	} else {
		c.negative++
		switch result.Decision {
		case "growth":
			c.falseGrowth++
		case "undecided":
			c.unknownNeg++
		}
	}
	if result.At > 0 {
		c.issued++
		if result.Lower <= truth && truth <= result.Upper {
			c.covered++
		}
	}
}

func (c *counts) merge(other counts) {
	c.positive += other.positive
	c.negative += other.negative
	c.falseGrowth += other.falseGrowth
	c.falseClear += other.falseClear
	c.unknownPos += other.unknownPos
	c.unknownNeg += other.unknownNeg
	c.covered += other.covered
	c.issued += other.issued
}

func decimal(v float64) string { return strconv.FormatFloat(v, 'g', 12, 64) }
func integer(v int64) string   { return strconv.FormatInt(v, 10) }
func rate(n, d int64) string {
	if d == 0 {
		return "NA"
	}
	return decimal(float64(n) / float64(d))
}

func countHeaders() []string {
	return []string{"positive_cells", "negative_cells", "false_growth", "false_exclusion", "undecided_positive",
		"undecided_negative", "covered", "intervals_issued"}
}

func (c counts) fields() []string {
	return []string{integer(c.positive), integer(c.negative), integer(c.falseGrowth), integer(c.falseClear),
		integer(c.unknownPos), integer(c.unknownNeg), integer(c.covered), integer(c.issued)}
}

type aggregate struct {
	counts
	withError, cost, blocks, singles, setups int64
	costs                                    []int
	elapsedNS                                []int64
}

func (a *aggregate) record(c counts, out outcome, elapsed int64) {
	a.merge(c)
	if c.falseGrowth+c.falseClear > 0 {
		a.withError++
	}
	a.cost += int64(out.cost)
	a.blocks += int64(out.blocks)
	a.singles += int64(out.singles)
	a.setups += int64(out.setups)
	a.costs = append(a.costs, out.cost)
	a.elapsedNS = append(a.elapsedNS, elapsed)
}

func (a aggregate) rates() []string {
	n := int64(len(a.costs))
	sort.Ints(a.costs)
	p95 := len(a.costs) - 1 - len(a.costs)/20 // nearest rank ceil(.95*n) minus one
	cells := a.positive + a.negative
	low, high := wilson95(a.withError, n)
	return []string{rate(a.falseGrowth, a.negative), rate(a.falseClear, a.positive),
		rate(a.unknownPos, a.positive), rate(a.unknownNeg, a.negative), rate(a.unknownPos+a.unknownNeg, cells),
		rate(cells-a.unknownPos-a.unknownNeg, n), rate(a.covered, a.issued), rate(a.withError, n),
		decimal(low), decimal(high), rate(a.cost, n), strconv.Itoa(a.costs[p95]), rate(a.blocks, n), rate(a.singles, n), rate(a.setups, n)}
}

// Wilson interval for Monte Carlo uncertainty in the per-replicate any-error rate.
// Correlated cells within a replicate are not treated as independent trials.
func wilson95(k, n int64) (float64, float64) {
	const z = 1.959963984540054
	p, size := float64(k)/float64(n), float64(n)
	w := z * z / size
	center := (p + w/2) / (1 + w)
	radius := z * math.Sqrt((p*(1-p)+w/4)/size) / (1 + w)
	return math.Max(0, center-radius), math.Min(1, center+radius)
}

type historyCount struct {
	runs, failures [2]int64
	pairs          int64
}

func (h *historyCount) add(obs model.Observation) {
	h.runs[obs.Version]++
	if obs.Failure {
		h.failures[obs.Version]++
	}
}

func (h historyCount) fields() []string {
	diff := "NA"
	if h.runs[0] > 0 && h.runs[1] > 0 {
		diff = decimal(float64(h.failures[1])/float64(h.runs[1]) - float64(h.failures[0])/float64(h.runs[0]))
	}
	return []string{integer(h.runs[0]), integer(h.failures[0]), integer(h.runs[1]), integer(h.failures[1]), diff, integer(h.pairs)}
}
