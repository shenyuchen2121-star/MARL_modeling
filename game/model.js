/* Offline inference for six independent group-level M18 investor/trustee dyads.
   Each new encounter receives its own recurrent states; policy previews are read-only. */
(() => {
  "use strict";

  const H = 16;
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const validStyles = ["cooperative", "individualistic"];

  function assertStyle(style) {
    if (!validStyles.includes(style)) throw new RangeError("Unknown M18 partner condition.");
  }

  function checkInvest(amount) {
    if (!Number.isInteger(amount) || amount < 0 || amount > 10) {
      throw new RangeError("Investment must be an integer from zero to ten.");
    }
  }

  // A small fixed matrix-vector multiply. No external numerical library is needed.
  function dot(row, x) {
    let sum = 0;
    for (let k = 0; k < row.length; k++) sum += row[k] * x[k];
    return sum;
  }

  function affine(matrix, x, bias) {
    return matrix.map((row, j) => dot(row, x) + bias[j]);
  }

  function policy(W, role, x, h, logTemperature, amountScale) {
    // The original cell uses (1 - z) * old + z * candidate and resets before U_h.
    const input = affine(W[role+".cell.weight_ih"], x, W[role+".cell.bias"]);
    const hh = W[role+".cell.weight_hh"];
    const z = h.map((_,j) => sigmoid(input[j] + dot(hh[j], h)));
    const reset = h.map((_,j) => sigmoid(input[H+j] + dot(hh[H+j],h)));
    const gated = h.map((v,j) => reset[j]*v);
    const hidden = h.map((v,j) => (1-z[j])*v + z[j]*Math.tanh(input[2*H+j]+dot(hh[2*H+j],gated)));
    const temp = Math.exp(logTemperature);
    const logits = affine(W[role+".policy.weight"],hidden,W[role+".policy.bias"]).map(v=>v/temp);
    const max = Math.max(...logits);
    const exps = logits.map(v => Math.exp(v-max));
    const sum = exps.reduce((a,b)=>a+b,0);
    const probabilities = exps.map(v=>v/sum);
    const grid = W[role === "investor" ? "investment_grid" : "return_grid"];
    const expectedProportion = dot(grid,probabilities);
    const entropy = -probabilities.reduce((out,p)=>out + (p>0 ? p*Math.log(p) : 0), 0);
    return {
      probabilities, hidden, expectedProportion, expectedAmount: amountScale*expectedProportion,
      entropy, value: affine(W[role+".critic.weight"],hidden,W[role+".critic.bias"])[0]
    };
  }

  // Categorical action sampling is separate from evaluating a policy expectation.
  function sample(probabilities, u=Math.random()) {
    if (!Number.isFinite(u) || u<0 || u>=1) throw new RangeError("u must lie in [0,1).");
    let cumulative = 0;
    for (let k=0; k<probabilities.length; k++) {
      cumulative += probabilities[k];
      if (u<cumulative) return k;
    }
    return probabilities.length-1;
  }

  // A condition-specific dyad supplies a trustee; a diagnostic-group dyad supplies an investor.
  function create({style="cooperative", reputation="positive", group=null}={}) {
    assertStyle(style);
    if (!["positive","negative"].includes(reputation)) throw new RangeError("Unknown reputation cue.");
    if (group !== null && !["ASD","HC"].includes(group)) throw new RangeError("Unknown investor group.");
    const sign = reputation === "positive" ? 1 : -1;
    const condition = (style === "cooperative" ? 0 : 2) + (sign > 0 ? 1 : 0);
    const names = ["Coop_NegRep","Coop_PosRep","Indi_NegRep","Indi_PosRep"];
    const W = window.TrustGroupWeights?.[group ?? names[condition]];
    if (!W) throw new Error("The fitted M18 partner weights could not be loaded.");
    let hi = Array(H).fill(Math.tanh(W.investor_baseline + sign * W.reputation_sensitivity));
    let ht = W.trustee_initial_bias.map(Math.tanh);
    let priorI = 0, priorR = 0, completed = 0;

    function investor() {
      return policy(W, "investor", [priorI, priorR], hi, W.investor_log_temperature, 10);
    }
    function trustee(i) {
      checkInvest(i);
      return policy(W, "trustee", [Math.fround(i/10), priorR, Math.fround(priorI-priorR)],
                    ht, -W.trustee_log_inverse_temperature[condition], 4*i);
    }
    function sampleInvestment(u) {
      return sample(investor().probabilities, u);
    }
    function sampleRepayment(i, u) {
      checkInvest(i);
      if (i === 0) return 0;
      // Draw the original 0?100 percent action, then settle the nearest whole token.
      return Math.round((4 * i * sample(trustee(i).probabilities, u)) / 100);
    }
    function observe(i, r) {
      checkInvest(i);
      if (!Number.isInteger(r) || r < 0 || r > 4*i) {
        throw new RangeError("Live repayments must be whole tokens within the available balance.");
      }
      if (completed >= 10) throw new RangeError("This M18 game is complete.");
      const inv = investor(), tr = trustee(i);
      hi = inv.hidden.slice(); ht = tr.hidden.slice();
      priorI = Math.fround(i / 10);
      priorR = Math.fround(r / 10) / 4;
      completed++;
      return {round: completed, investor: inv, trustee: tr,
              investorPayoff: 10 - i + r, trusteePayoff: 4*i - r};
    }
    return Object.freeze({investor, trustee, observe, sampleInvestment, sampleRepayment,
                          get rounds(){return completed;}});
  }

  window.TrustModel = Object.freeze({create, sample, metadata: Object.freeze({
    study: "M18", hiddenUnits: 16, epochs: 500, dyads: 6, trusteeActions: 101, investorActions: 11
  })});
})();
