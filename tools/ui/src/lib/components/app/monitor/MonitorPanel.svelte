<script lang="ts">
	import { apiFetch } from '$lib/utils';
	import { onMount } from 'svelte';
	import Sparkline from './Sparkline.svelte';
	import TrendChart from './TrendChart.svelte';
	import type { TrendPoint } from './TrendChart.svelte';

	interface MoeBucket {
		tokens: number;
		steps?: number;
		time_us: number;
	}

	interface MoeCounters {
		pairs: number;
		miss: number;
		ssd: number;
		vram_used: number;
		vram_rows: number;
		ram_committed: number;
		ram_avail: number;
		dup_tier: number;
		promote: number;
		demote: number;
		swap: number;
		compact: number;
		fill_enq: number;
		fill_blocked: number;
		layers: number;
		t_layer_ns: number;
		t_fetch_ns: number;
		layer_count: number;
	}

	interface MoeStatsResponse {
		t_ms: number;
		prompt: MoeBucket;
		predict: MoeBucket;
		n_prompt_cached: number;
		moe?: MoeCounters;
	}

	// one windowed sample: the rates between two consecutive polls
	interface Sample {
		t_ms: number;
		decode_tps: number | null;
		prefill_tps: number | null;
		vram_hit: number | null;
		ssd_frac: number | null;
		fetch_share: number | null;
	}

	const POLL_MS = 1000;
	// ~5 minutes of 1 s samples of history
	const HISTORY_LIMIT = 300;

	let response = $state<MoeStatsResponse | null>(null);
	let error = $state<string | null>(null);
	let history = $state<Sample[]>([]);
	let prev = $state<MoeStatsResponse | null>(null);

	onMount(() => {
		void poll();

		const id = setInterval(() => {
			void poll();
		}, POLL_MS);

		return () => clearInterval(id);
	});

	async function poll(): Promise<void> {
		try {
			const data = await apiFetch<MoeStatsResponse>('./moe-stats', { authOnly: true });

			error = null;

			if (prev !== null) {
				const sample = toSample(prev, data);

				if (sample !== null) {
					history = [...history, sample].slice(-HISTORY_LIMIT);
				}
			}

			prev = data;
			response = data;
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		}
	}

	// the windowed rates between two polls; null when a counter reset or the
	// window is empty (idle: no tokens, no selections)
	function toSample(a: MoeStatsResponse, b: MoeStatsResponse): Sample | null {
		const d_predict_t = b.predict.tokens - a.predict.tokens;
		const d_predict_us = b.predict.time_us - a.predict.time_us;
		const d_prompt_t = b.prompt.tokens - a.prompt.tokens;
		const d_prompt_us = b.prompt.time_us - a.prompt.time_us;

		if (d_predict_t < 0 || d_predict_us < 0 || d_prompt_t < 0 || d_prompt_us < 0) {
			return null;
		}

		const sample: Sample = {
			t_ms: b.t_ms,
			decode_tps: d_predict_us > 0 ? d_predict_t / (d_predict_us / 1e6) : null,
			prefill_tps: d_prompt_us > 0 ? d_prompt_t / (d_prompt_us / 1e6) : null,
			vram_hit: null,
			ssd_frac: null,
			fetch_share: null
		};

		if (a.moe !== undefined && b.moe !== undefined) {
			const d_pairs = b.moe.pairs - a.moe.pairs;
			const d_miss = b.moe.miss - a.moe.miss;
			const d_ssd = b.moe.ssd - a.moe.ssd;
			const d_layer_ns = b.moe.t_layer_ns - a.moe.t_layer_ns;
			const d_fetch_ns = b.moe.t_fetch_ns - a.moe.t_fetch_ns;

			if (d_pairs >= 0) {
				sample.vram_hit = d_pairs > 0 ? 1 - d_miss / d_pairs : null;
				sample.ssd_frac = d_pairs > 0 ? d_ssd / d_pairs : null;
			}

			if (d_layer_ns > 0) {
				sample.fetch_share = d_fetch_ns / d_layer_ns;
			}
		}

		return sample;
	}

	const series = $derived.by(() => {
		const pick = (key: keyof Sample): number[] =>
			history.map((s) => s[key]).filter((v): v is number => v !== null);

		return {
			decode: pick('decode_tps'),
			prefill: pick('prefill_tps'),
			hit: pick('vram_hit'),
			ssd: pick('ssd_frac'),
			fetch: pick('fetch_share')
		};
	});

	const moe = $derived(response?.moe ?? null);

	// the VRAM hit series for the trend chart (the idle samples have no
	// selections and are dropped)
	const hit_series = $derived.by((): TrendPoint[] =>
		history
			.filter((s) => s.vram_hit !== null)
			.map((s) => ({ t: s.t_ms, v: s.vram_hit as number }))
	);

	const last = $derived.by(() => {
		const s = history.at(-1);

		return {
			decode_tps: s?.decode_tps ?? null,
			prefill_tps: s?.prefill_tps ?? null,
			vram_hit: s?.vram_hit ?? null,
			ssd_frac: s?.ssd_frac ?? null,
			fetch_share: s?.fetch_share ?? null
		};
	});

	// the session averages from the cumulative counters
	const decode_avg = $derived.by(() => {
		const t = response?.predict;

		return t !== undefined && t.time_us > 0 ? t.tokens / (t.time_us / 1e6) : null;
	});

	const hit_cum = $derived.by(() => {
		const m = moe;

		return m !== null && m.pairs > 0 ? 1 - m.miss / m.pairs : null;
	});

	const vram_pct = $derived(moe !== null && moe.vram_rows > 0 ? moe.vram_used / moe.vram_rows : 0);

	const ram_pct = $derived.by(() => {
		if (moe === null) {
			return 0;
		}

		const total = moe.ram_committed + moe.ram_avail;

		return total > 0 ? moe.ram_committed / total : 0;
	});

	const ssd_cum = $derived.by(() => {
		const m = moe;

		return m !== null && m.pairs > 0 ? m.ssd / m.pairs : null;
	});

	function fmt(value: number | null, digits: number): string {
		return value === null ? '--' : value.toFixed(digits);
	}

	function fmt_pct(value: number | null): string {
		return value === null ? '--' : `${(value * 100).toFixed(1)}%`;
	}

	function fmt_int(value: number): string {
		return Math.round(value).toLocaleString('en-US');
	}

	function fmt_gb(bytes: number): string {
		return `${(bytes / 1e9).toFixed(1)} GB`;
	}
</script>

{#snippet metricCard(title: string, value: string, sub: string, values: number[])}
	<div class="flex flex-col gap-2 rounded-2xl border border-border bg-card p-4">
		<span class="text-xs font-medium tracking-wide text-muted-foreground uppercase">{title}</span>

		<span class="text-2xl font-semibold tabular-nums">{value}</span>

		<Sparkline values={values} class="text-muted-foreground/80" />

		<span class="text-xs text-muted-foreground">{sub}</span>
	</div>
{/snippet}

{#if error !== null && response === null}
	<div class="rounded-2xl border border-border bg-card p-4 text-sm text-muted-foreground">
		Unable to reach the server: {error}
	</div>
{:else}
	<div class="flex flex-col gap-3">
		<div class="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
			<span class="flex items-center gap-1.5">
				<span
					class="h-2 w-2 rounded-full {error === null
						? 'bg-emerald-500'
						: 'bg-destructive'}"
				></span>

				{error === null ? 'Live (1 s poll)' : error}
			</span>

			{#if moe !== null}
				<span>
					distribution {moe.dup_tier === 0 ? 'ok' : `dup=${fmt_int(moe.dup_tier)}`}
				</span>

				<span>MoE layers {fmt_int(moe.layer_count)}</span>

				<span>fill enq {fmt_int(moe.fill_enq)} / blocked {fmt_int(moe.fill_blocked)}</span>
			{/if}

			<span>cached prompt {fmt_int(response?.n_prompt_cached ?? 0)}</span>
		</div>

		<div class="flex flex-col gap-2 rounded-2xl border border-border bg-card p-4">
			<div class="flex flex-wrap items-baseline justify-between gap-2">
				<span class="text-xs font-medium tracking-wide text-muted-foreground uppercase">
					VRAM hit rate
				</span>

				<span class="text-xs tabular-nums text-muted-foreground">
					{fmt_pct(last.vram_hit)} now - session {fmt_pct(hit_cum)}
				</span>
			</div>

			<TrendChart points={hit_series} window_s={300} class="text-emerald-500" />
		</div>

		<div class="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
			{@render metricCard(
				'Decode',
				`${fmt(last.decode_tps, 1)} t/s`,
				`session avg ${fmt(decode_avg, 1)} t/s`,
				series.decode
			)}

			{@render metricCard(
				'Prefill',
				`${fmt(last.prefill_tps, 1)} t/s`,
				`cached prompt ${fmt_int(response?.n_prompt_cached ?? 0)}`,
				series.prefill
			)}

			{@render metricCard(
				'VRAM hit',
				fmt_pct(last.vram_hit),
				`session avg ${fmt_pct(hit_cum)}`,
				series.hit
			)}

			{@render metricCard('SSD', fmt_pct(last.ssd_frac), `session avg ${fmt_pct(ssd_cum)}`, series.ssd)}

			<div class="flex flex-col gap-2 rounded-2xl border border-border bg-card p-4">
				<span class="text-xs font-medium tracking-wide text-muted-foreground uppercase">
					Experts in VRAM
				</span>

				<span class="text-2xl font-semibold tabular-nums">
					{moe === null ? '--' : `${fmt_int(moe.vram_used)} / ${fmt_int(moe.vram_rows)}`}
				</span>

				<div class="h-2 w-full overflow-hidden rounded-full bg-muted">
					<div class="h-full rounded-full bg-foreground/70" style="width: {(vram_pct * 100).toFixed(1)}%"></div>
				</div>

				<span class="text-xs text-muted-foreground">
					{moe === null ? 'no MoE stream' : `${fmt_pct(vram_pct)} of the region rows`}
				</span>
			</div>

			<div class="flex flex-col gap-2 rounded-2xl border border-border bg-card p-4">
				<span class="text-xs font-medium tracking-wide text-muted-foreground uppercase">RAM pool</span>

				<span class="text-2xl font-semibold tabular-nums">
					{moe === null ? '--' : fmt_gb(moe.ram_committed)}
				</span>

				<div class="h-2 w-full overflow-hidden rounded-full bg-muted">
					<div class="h-full rounded-full bg-foreground/70" style="width: {(ram_pct * 100).toFixed(1)}%"></div>
				</div>

				<span class="text-xs text-muted-foreground">
					{moe === null ? 'no MoE stream' : `${fmt_gb(moe.ram_avail)} free`}
				</span>
			</div>

			<div class="flex flex-col gap-2 rounded-2xl border border-border bg-card p-4">
				<span class="text-xs font-medium tracking-wide text-muted-foreground uppercase">Moves</span>

				<div class="grid grid-cols-2 gap-x-4 gap-y-1 text-sm tabular-nums">
					<span class="text-muted-foreground">promote</span>
					<span class="text-right">{moe === null ? '--' : fmt_int(moe.promote)}</span>

					<span class="text-muted-foreground">demote</span>
					<span class="text-right">{moe === null ? '--' : fmt_int(moe.demote)}</span>

					<span class="text-muted-foreground">swap</span>
					<span class="text-right">{moe === null ? '--' : fmt_int(moe.swap)}</span>

					<span class="text-muted-foreground">compact</span>
					<span class="text-right">{moe === null ? '--' : fmt_int(moe.compact)}</span>
				</div>

				<span class="mt-auto text-xs text-muted-foreground">since the server start</span>
			</div>

			{@render metricCard(
				'Fetch share',
				fmt_pct(last.fetch_share),
				moe === null || moe.layers === 0
					? 'decode time in RAM/SSD fetch'
					: `${fmt((moe.t_fetch_ns / moe.layers / 1e3), 1)} us per layer visit`,
				series.fetch
			)}
		</div>

		{#if moe === null}
			<div class="rounded-2xl border border-border bg-card p-4 text-sm text-muted-foreground">
				This server has no MoE stream: start it with the streaming MoE flag to fill these cards.
			</div>
		{/if}
	</div>
{/if}