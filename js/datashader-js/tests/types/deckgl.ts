// Compile-only check of the @holoviz/datashader-js/deckgl declarations against deck.gl's. deck.gl's own
// declarations are not checked (skipLibCheck): they need its transitive type packages.
import { DatashaderLayer, lngLatToMeters, type AggregateSource, type HoverCell, type SelectionReport } from '@holoviz/datashader-js/deckgl';
export function deckLayer(source: AggregateSource | null): DatashaderLayer {
  const [x, y] = lngLatToMeters(-74, 40.7);
  const layer = new DatashaderLayer({
    id: 'points',
    data: { x: new Float64Array([x]), y: new Float64Array([y]) },
    coordinates: 'mercator',
    agg: 'count_cat',
    category: 'cat',
    color_key: ['#ff0000', [0, 255, 0]],
    dynspread: true,
    aggregateSource: source,
    selectionTool: 'lasso',
    pickable: true,
    onSelect: (s: SelectionReport | null) => void s?.indices(),
  });
  new DatashaderLayer({ id: 'geo', data: new ArrayBuffer(0), geometry: 'geometry', values: 'value', coordinates: null });
  // @ts-expect-error selectionTool is 'box', 'lasso' or null
  new DatashaderLayer({ selectionTool: 'circle' });
  return layer;
}

export function tooltip(cell: HoverCell | null): string | null {
  return cell == null ? null : `${cell.count ?? cell.value}`;
}

// A host's own deck.gl classes, as panel-deckgl passes them to a layer module.
import { createDatashaderLayer, type DatashaderLayerInstance } from '@holoviz/datashader-js/deckgl-layer';
import { CompositeLayer } from '@deck.gl/core';
import { BitmapLayer, PathLayer, SolidPolygonLayer } from '@deck.gl/layers';
export function hostLayer(): Promise<SelectionReport | null> {
  const Layer = createDatashaderLayer({ CompositeLayer, BitmapLayer, PathLayer, SolidPolygonLayer });
  const layer: DatashaderLayerInstance = new Layer({ id: 'host', coordinates: 'cartesian', selectionTool: 'box' });
  return layer.select({ type: 'box', x_range: [0, 1], y_range: [0, 1] });
}

import { ZonalLayer, createZonalLayer, type ZonalHover, type ZonalRequest } from '@holoviz/datashader-js/deckgl';
export function zonalLayer(request: (req: ZonalRequest) => Promise<ArrayBuffer>): ZonalLayer {
  const Host = createZonalLayer({ CompositeLayer, SolidPolygonLayer, PathLayer });
  new Host({ id: 'host', data: [] });
  return new ZonalLayer({
    id: 'zones',
    data: { type: 'FeatureCollection', features: [] },
    points: { lon: new Float64Array(1), lat: new Float64Array(1), t: new Float64Array(1) },
    x: 'lon', y: 'lat', time: 't',
    agg: 'count', timeWindow: [0, 1000], cmap: 'fire', how: 'linear',
    zonalSource: request,
    pickable: true,
    onValues: ({ values }) => void values.length,
  });
}

export function zonalTooltip(zone: ZonalHover | null): string | null {
  return zone == null ? null : `${zone.index}: ${zone.value ?? ''}`;
}
