<script lang="ts">
	export interface TrendPoint {
		/** the sample timestamp, ms since epoch */
		t: number;
		/** the sample value, 0..1 */
		v: number;
	}

	interface Props {
		points: TrendPoint[];
		/** the x-axis window in seconds */
		window_s?: number;
		class?: string;
	}

	let { points, window_s = 300, class: className = '' }: Props = $props();

	const W = 640;
	const H = 170;
	const PAD_L = 38;
	const PAD_R = 10;
	const PAD_T = 10;
	const PAD_B = 26;

	const X0 = PAD_L;
	const X1 = W - PAD_R;
	const Y0 = PAD_T;
	const Y1 = H - PAD_B;

	const Y_TICKS = [0, 0.25, 0.5, 0.75, 1];

	function fmt_rel(seconds: number): string {
		if (seconds === 0) {
			return 'now';
		}

		return seconds % 60 === 0 ? `-${seconds / 60}m` : `-${seconds}s`;
	}

	const chart = $derived.by(() => {
		if (points.length < 2) {
			return null;
		}

		const t_now = points[points.length - 1].t;
		const t_start = t_now - window_s * 1000;
		const vis = points.filter((p) => p.t >= t_start);

		if (vis.length < 2) {
			return null;
		}

		const x = (t: number): number => X0 + ((t - t_start) / (window_s * 1000)) * (X1 - X0);
		const y = (v: number): number => Y1 - Math.min(1, Math.max(0, v)) * (Y1 - Y0);

		const line = vis.map((p) => `${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join(' ');

		const area =
			`M ${x(vis[0].t).toFixed(1)} ${Y1} L ` +
			vis.map((p) => `${x(p.t).toFixed(1)} ${y(p.v).toFixed(1)}`).join(' L ') +
			` L ${x(vis[vis.length - 1].t).toFixed(1)} ${Y1} Z`;

		const step_s = Math.max(1, Math.round(window_s / 5));
		const x_ticks: { x: number; label: string }[] = [];

		for (let k = 0; k * step_s <= window_s; k++) {
			x_ticks.push({ x: x(t_now - k * step_s * 1000), label: fmt_rel(k * step_s) });
		}

		const last = vis[vis.length - 1];

		return {
			area,
			line,
			x_ticks,
			last: { x: x(last.t), y: y(last.v) }
		};
	});
</script>

{#if chart === null}
	<div class="flex h-40 items-center justify-center text-sm text-muted-foreground">
		Waiting for samples...
	</div>
{:else}
	<svg aria-hidden="true" class={['w-full', className]} viewBox="0 0 {W} {H}">
		{#each Y_TICKS as v (v)}
			<line
				stroke="currentColor"
				stroke-opacity="0.15"
				stroke-width="1"
				x1={X0}
				x2={X1}
				y1={Y1 - v * (Y1 - Y0)}
				y2={Y1 - v * (Y1 - Y0)}
			/>

			<text
				class="fill-muted-foreground text-[10px] tabular-nums"
				text-anchor="end"
				x={X0 - 6}
				y={Y1 - v * (Y1 - Y0) + 3}
			>
				{Math.round(v * 100)}%
			</text>
		{/each}

		{#each chart.x_ticks as tick (tick.label)}
			<line
				stroke="currentColor"
				stroke-opacity="0.1"
				stroke-width="1"
				x1={tick.x}
				x2={tick.x}
				y1={Y0}
				y2={Y1}
			/>

			<text class="fill-muted-foreground text-[10px]" text-anchor="middle" x={tick.x} y={Y1 + 16}>
				{tick.label}
			</text>
		{/each}

		<path d={chart.area} fill="currentColor" fill-opacity="0.08" stroke="none" />

		<polyline
			fill="none"
			points={chart.line}
			stroke="currentColor"
			stroke-linecap="round"
			stroke-linejoin="round"
			stroke-width="1.5"
			vector-effect="non-scaling-stroke"
		/>

		<circle cx={chart.last.x} cy={chart.last.y} fill="currentColor" r="2.5" />
	</svg>
{/if}