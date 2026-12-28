import React, { useEffect, useRef } from 'react';
import { createChart, ColorType, IChartApi, LineStyle, SeriesMarker, Time } from 'lightweight-charts';
import { WadaPalette } from '../theme/wadaPalettes';

interface CandlePoint {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
}

interface LinePoint {
  time: string;
  value: number;
}

interface VolumePoint {
  time: string;
  value: number;
  up: boolean;
}

interface KapPin {
  time_str?: string;
  category?: string;
  sentiment?: string;
  title?: string;
}

interface CandleChartProps {
  candles: CandlePoint[];
  volumes: VolumePoint[];
  sma20: LinePoint[];
  sma50: LinePoint[];
  sma200: LinePoint[];
  kapEvents: KapPin[];
  showKapPins: boolean;
  palette: WadaPalette;
  resetTrigger?: number;
}

function parseKapDate(raw?: string): string | null {
  if (!raw) return null;
  const s = raw.trim().slice(0, 10);
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) return s;
  const m = s.match(/^(\d{2})\.(\d{2})\.(\d{4})$/);
  if (m) return `${m[3]}-${m[2]}-${m[1]}`;
  return null;
}

export const CandleChart: React.FC<CandleChartProps> = ({
  candles,
  volumes,
  sma20,
  sma50,
  sma200,
  kapEvents,
  showKapPins,
  palette,
  resetTrigger = 0,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !candles.length) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: 460,
      layout: {
        background: { type: ColorType.Solid, color: palette.surface },
        textColor: palette.textMuted,
        fontFamily: 'Inter, sans-serif',
      },
      grid: {
        vertLines: { color: palette.isLight ? 'rgba(31,58,82,0.08)' : 'rgba(136,179,206,0.09)' },
        horzLines: { color: palette.isLight ? 'rgba(31,58,82,0.08)' : 'rgba(136,179,206,0.09)' },
      },
      rightPriceScale: { borderColor: palette.border },
      timeScale: { borderColor: palette.border, timeVisible: false },
      crosshair: { mode: 1 },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: palette.pos,
      downColor: palette.neg,
      borderUpColor: palette.pos,
      borderDownColor: palette.neg,
      wickUpColor: palette.pos,
      wickDownColor: palette.neg,
    });
    candleSeries.setData(candles.map((c) => ({ ...c, time: c.time as Time })));

    if (showKapPins && kapEvents.length > 0) {
      const candleDates = new Set(candles.map((c) => c.time));
      const markers: SeriesMarker<Time>[] = [];
      for (const ev of kapEvents.slice(0, 12)) {
        const dt = parseKapDate(ev.time_str);
        if (!dt || !candleDates.has(dt)) continue;
        const sent = String(ev.sentiment || '').toLowerCase();
        const col = sent.includes('pozitif') ? palette.pos : sent.includes('negatif') ? palette.neg : palette.accentHi;
        markers.push({
          time: dt as Time,
          position: 'aboveBar',
          color: col,
          shape: 'circle',
          text: String(ev.category || 'KAP').slice(0, 10),
        });
      }
      markers.sort((a, b) => String(a.time).localeCompare(String(b.time)));
      if (markers.length) candleSeries.setMarkers(markers);
    }

    if (sma20.length) {
      const s20 = chart.addLineSeries({ color: palette.accentHi, lineWidth: 1, title: 'SMA 20' });
      s20.setData(sma20.map((p) => ({ time: p.time as Time, value: p.value })));
    }
    if (sma50.length) {
      const s50 = chart.addLineSeries({ color: palette.sec, lineWidth: 2, title: 'SMA 50' });
      s50.setData(sma50.map((p) => ({ time: p.time as Time, value: p.value })));
    }
    if (sma200.length) {
      const s200 = chart.addLineSeries({
        color: palette.tert,
        lineWidth: 2,
        lineStyle: LineStyle.Dotted,
        title: 'SMA 200',
      });
      s200.setData(sma200.map((p) => ({ time: p.time as Time, value: p.value })));
    }

    if (volumes.length) {
      const volSeries = chart.addHistogramSeries({
        priceFormat: { type: 'volume' },
        priceScaleId: '',
      });
      volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
      volSeries.setData(
        volumes.map((v) => ({
          time: v.time as Time,
          value: v.value,
          color: v.up ? `${palette.pos}55` : `${palette.neg}55`,
        })),
      );
    }

    chart.timeScale().fitContent();
    chartRef.current = chart;

    const ro = new ResizeObserver(() => {
      if (el) chart.applyOptions({ width: el.clientWidth });
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chartRef.current = null;
      chart.remove();
    };
  }, [candles, volumes, sma20, sma50, sma200, kapEvents, showKapPins, palette]);

  useEffect(() => {
    if (!resetTrigger || !chartRef.current) return;
    chartRef.current.priceScale('right').applyOptions({ autoScale: true });
    chartRef.current.timeScale().fitContent();
  }, [resetTrigger]);

  return <div ref={containerRef} style={{ width: '100%', height: 460, borderRadius: 10, overflow: 'hidden', border: '1px solid var(--wada-border)' }} />;
};
