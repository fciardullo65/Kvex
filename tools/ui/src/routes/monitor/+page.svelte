<script lang="ts">
	import MonitorPanel from '$lib/components/app/monitor/MonitorPanel.svelte';
	import { APP_NAME } from '$lib/constants';
</script>

<svelte:head>
	<title>Monitor - {APP_NAME}</title>
</svelte:head>

<div class="mx-auto flex h-[100dvh] w-full max-w-7xl flex-col gap-6 px-4 pt-12 md:px-8 md:pt-6">
	<div class="flex min-w-0 flex-col gap-1">
		<h1 class="text-2xl font-semibold tracking-tight">Monitor</h1>

		<p class="text-sm text-muted-foreground">
			MoE streaming: the decode hit rates, the residency and the tier moves, polled every second.
		</p>
	</div>

	<MonitorPanel />
</div>