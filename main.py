"""BTC 24h race bot (agent-fun/bars-replay/v1, Python 3.13, stdlib only).

Strategy: slow trend-following on 1-minute cbBTC/USDC bars, built to survive
an unseen 24h window rather than to squeeze the dev window.

  Entry (long only, one position, full cash):
    - 60-minute momentum positive: close above the close 60 bars ago
      (first entry: any positive momentum; re-entry after a winning exit:
      momentum above +40 bps, so bounces have to prove themselves);
    - independent confirmation: close above the 60-bar EMA (trend filter);
    - at most 6 round trips per window, 120-bar cooldown after any exit;
    - pool-depth guard: shrink the order so its modelled price impact
      stays under 25 bps (the pool is deep, so this rarely binds).

  Exits (whichever fires first):
    - trailing stop: close 200 bps below the highest close since entry;
    - hard stop: close 250 bps below the entry price.

  Kill-switch (drawdown throttle, hard floor): after any losing round trip
  (realised proceeds below the entry cost, measured on the fill report,
  not on a mark) the bot stops trading for the rest of the window. One
  bad trade is information; a second one in a regime the strategy
  misreads is how a -2% day becomes -5%. Max drawdown on the dev window
  is 1.94%.

  Order handling: every order carries an explicit client id, and the
  next batch's fill report is what confirms it. A rejected order never
  counts as a trade (no trip, no loss, no cooldown) and never blocks a
  later attempt; a filled sell is what finalises the round trip, priced
  from its own fill report.

  Costs: every round trip pays ~4 bps fee + 2 bps slippage + ~14 bps of
  constant-product impact at full size on this pool (~40 bps total), so
  the bot only trades when the 60-minute trend is with it and then holds
  for the move instead of churning. 1 trade on the dev window.

  Determinism: pure functions of the bars seen so far (float EMA and
  momentum ratios, IEEE 754, same order every run). No randomness, no
  wall clock, no network, no environment reads, no dict/set iteration
  order dependence (single symbol, list order from hello).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

# --- tuned parameters (5; chosen on walk-forward OOS folds, plateau centre) ---
MOM_N = 60            # momentum lookback, bars
MOM_BPS = 0           # entry threshold, bps of 60-min return
REENTRY_BPS = 40      # re-entry threshold after a winning exit, bps
TRAIL_BPS = 200       # trailing stop below highest close since entry, bps
HARD_BPS = 250        # hard stop below entry price, bps
# --- fixed policy (not tuned) ---
EMA_SPAN = 60         # trend-filter EMA span, bars
COOLDOWN = 120        # bars to wait after any exit before re-entering
MAX_TRIPS = 6         # round-trip cap per window
MAX_IMPACT_BPS = 25   # shrink the order if its modelled impact exceeds this
MAX_SLIPPAGE_BPS = 100  # 1% past the close the order was decided on


class Bot:
    def __init__(self):
        self.closes = []          # int closes, price_scale units
        self.ema = None           # float EMA(EMA_SPAN) of closes
        self.ema_warm = []        # closes collected while seeding the EMA
        self.peak = 0             # highest close since entry (int)
        self.entry_px = 0         # fill price of the open position (int)
        self.entry_cost = 0       # cash outlay of the open position (quote units)
        self.last_exit_seq = -10 ** 9
        self.trips = 0
        self.losses = 0           # losing round trips so far (kill-switch)
        self.entered_once = False
        self.pending_buy = None   # client id of an unconfirmed buy, else None
        self.pending_sell = None  # client id of an unconfirmed sell, else None
        self.next_id = 1

    def push(self, close):
        """Fold one close into the indicator state (causal: uses only this bar and earlier)."""
        self.closes.append(close)
        if self.ema is None:
            self.ema_warm.append(close)
            if len(self.ema_warm) == EMA_SPAN:
                self.ema = sum(self.ema_warm) / float(EMA_SPAN)
        else:
            k = 2.0 / (EMA_SPAN + 1)
            self.ema = self.ema + k * (close - self.ema)

    def momentum_bps(self):
        """60-minute return in bps, as a float; None before enough history."""
        if len(self.closes) <= MOM_N:
            return None
        now = self.closes[-1]
        then = self.closes[-1 - MOM_N]
        return (now / then - 1.0) * 10000.0

    def on_batch(self, state, batch):
        for bar in batch["bars"]:
            if bar["symbol"] == SYMBOL:
                self.push(int(bar["c"]))
        self._confirm_fills(batch.get("fills") or [], state.seq)
        if state.warming_up:
            return []

        held = state.positions.get(SYMBOL)
        if held is not None:
            return self._maybe_exit(state, held)
        if self.pending_buy is not None:
            return []  # buy sent, fill not yet reported; do not double up
        return self._maybe_enter(state)

    def _confirm_fills(self, fills, seq):
        """Fold the previous batch's fill report in: only a filled order
        counts. A rejected order is rolled back as if never sent."""
        for f in fills:
            if f["symbol"] != SYMBOL:
                continue
            cid = f["client_id"]
            if cid == self.pending_buy:
                self.pending_buy = None
                if f["status"] == "filled":
                    # Exact entry cost: notional plus the fee paid.
                    self.entry_cost = int(f["notional_quote_units"]) + int(f["fee_quote_units"])
                    self.entry_px = int(f["price"])
                    if int(f["price"]) > self.peak:
                        self.peak = int(f["price"])
                else:
                    # Buy never happened: the entry attempt is void.
                    self.entered_once = False
                    self.peak = 0
                    self.entry_px = 0
                    self.entry_cost = 0
            elif cid == self.pending_sell:
                self.pending_sell = None
                if f["status"] == "filled":
                    # Exact round-trip PnL: proceeds net of fee minus cost.
                    proceeds = int(f["notional_quote_units"]) - int(f["fee_quote_units"])
                    if proceeds < self.entry_cost:
                        self.losses += 1
                    self.trips += 1
                    self.last_exit_seq = seq
                    self.entry_cost = 0
                    self.entry_px = 0
                    self.peak = 0
                # A rejected sell changes nothing: the position is still
                # open and the exit is re-decided from the live price.

    def _maybe_exit(self, state, held):
        close = self.closes[-1]
        if close > self.peak:
            self.peak = close
        trail_px = self.peak - self.peak * TRAIL_BPS // 10000
        hard_px = self.entry_px - self.entry_px * HARD_BPS // 10000
        if close < trail_px or close < hard_px:
            # Counting happens only when the fill report confirms the
            # sell, so a rejected sell can be re-sent without double
            # counting the trip or the loss.
            cid = "s%d" % self.next_id
            self.next_id += 1
            self.pending_sell = cid
            return [{"side": "sell", "symbol": SYMBOL, "qty": held.qty,
                     "client_id": cid,
                     "max_slippage_bps": MAX_SLIPPAGE_BPS}]
        return []

    def _maybe_enter(self, state):
        if self.losses >= 1:
            return []  # kill-switch: one losing round trip ends trading
        if self.trips >= MAX_TRIPS:
            return []
        if state.seq - self.last_exit_seq < COOLDOWN:
            return []
        if len(self.closes) <= MOM_N or self.ema is None:
            return []
        close = self.closes[-1]
        if close <= self.ema:
            return []  # trend filter: long only when the 60-bar trend is up
        mom = self.momentum_bps()
        threshold = REENTRY_BPS if self.entered_once else MOM_BPS
        if mom is None or mom <= threshold:
            return []
        cash = state.cash
        if cash < int(state.hello["fees"]["min_notional_quote_units"]):
            return []
        # Depth guard: shrink so modelled impact stays under MAX_IMPACT_BPS.
        amount = cash
        impact = state.impact_bps(SYMBOL, amount)
        if impact is not None and impact > MAX_IMPACT_BPS:
            depth = state.depth_at(SYMBOL)
            if depth:
                amount = depth[0] * MAX_IMPACT_BPS // 10000
        if amount < int(state.hello["fees"]["min_notional_quote_units"]):
            return []
        self.peak = close
        self.entry_px = close
        self.entered_once = True
        cid = "b%d" % self.next_id
        self.next_id += 1
        self.pending_buy = cid
        return [{"side": "buy", "symbol": SYMBOL,
                 "notional_quote_units": amount,
                 "client_id": cid,
                 "max_slippage_bps": MAX_SLIPPAGE_BPS}]


def main():
    bot = Bot()
    makefun_bars.run(bot.on_batch)


if __name__ == "__main__":
    main()
