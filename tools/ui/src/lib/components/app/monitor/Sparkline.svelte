<script lang="ts">
	interface Props {
		values: number[];
		class?: string;
	}

	let { values, class: className = '' }: Props = $props();

	const VIEW_W = 100;
	const VIEW_H = 28;
	const PAD = 2;

	// polyline points normalized to the viewBox; a flat series sits in the middle
	const points = $derived.by(() => {
		if (values.length < 2) {
			return '';
		}

		let min = Infinity;
		let max = -Infinity;

		for (const v of values) {
			if (v < min) {
				min = v;
			}

			if (v > max) {
				max = v;
			}
		}

		const span = max - min;
		const last = values.length - 1;

		return values
			.map((v, i) => {
				const x = (i / last) * VIEW_W;
				const y = span > 0 ? VIEW_H - PAD - ((v - min) / span) * (VIEW_H - 2 * PAD) : VIEW_H / 2;

				return `${x.toFixed(2)},${y.toFixed(2)}`;
			})
			.join(' ');
	});
</script>

<svg
	aria-hidden="true"
	class={['h-7 w-full', className]}
	preserveAspectRatio="none"
	viewBox="0 0 {VIEW_W} {VIEW_H}"
>
	{#if points}
		<polyline
			fill="none"
			points={points}
			stroke="currentColor"
			stroke-linecap="round"
			stroke-linejoin="round"
			stroke-width="1.5"
			vector-effect="non-scaling-stroke"
		/>
	{/if}
</svg>