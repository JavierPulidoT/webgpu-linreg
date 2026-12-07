// export.ts — Descarga de resultados para el análisis en Python y el artículo.

import { CSV_COLUMNS, RunResult } from './types';

function download(filename: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadCsv(results: RunResult[]) {
  const rows = results.map((r) => CSV_COLUMNS.map((k) => String(r[k])).join(','));
  download('web_results.csv', [CSV_COLUMNS.join(','), ...rows].join('\n'), 'text/csv');
}

export function downloadHistories(histories: Record<string, { epoch: number; mse: number }[]>) {
  download('web_histories.json', JSON.stringify(histories, null, 1), 'application/json');
}
