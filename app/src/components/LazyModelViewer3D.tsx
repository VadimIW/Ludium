import { Suspense, lazy, type ComponentProps } from 'react';
import { RefreshCw } from 'lucide-react';
import type { ModelViewer3D as Viewer } from './ModelViewer3D';

// three.js is ~630 kB of the bundle: load it after the page is on screen (and on the
// Generations page only once a preview is opened) instead of before the page can render
const ModelViewer3D = lazy(() =>
  import('./ModelViewer3D').then((m) => ({ default: m.ModelViewer3D }))
);

export function LazyModelViewer3D(props: ComponentProps<typeof Viewer>) {
  return (
    <Suspense
      fallback={
        <div
          className={`flex items-center justify-center bg-obsidian text-gold ${
            props.className ?? 'w-full h-full min-h-[260px]'
          }`}
        >
          <RefreshCw className="h-5 w-5 animate-spin" />
        </div>
      }
    >
      <ModelViewer3D {...props} />
    </Suspense>
  );
}
