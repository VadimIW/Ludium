import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { Eye, RotateCw, Grid as GridIcon, Box, RefreshCw } from 'lucide-react';

interface ModelViewer3DProps {
  /** Raw GLB bytes of the model to show */
  modelData?: ArrayBuffer | null;
  assetName?: string;
  className?: string;
  /** Shown when there is no model to display */
  emptyMessage?: string;
  /** GLB drawn as a wireframe over the model in the same space (collision hulls) */
  overlayData?: ArrayBuffer | null;
}

// Free GPU geometry, material, and texture resources
function disposeMaterial(mat: THREE.Material) {
  for (const key of Object.keys(mat)) {
    const val = (mat as unknown as Record<string, unknown>)[key];
    if (val && typeof val === 'object' && 'isTexture' in val && typeof (val as THREE.Texture).dispose === 'function') {
      (val as THREE.Texture).dispose();
    }
  }
  mat.dispose();
}

function disposeObject(obj: THREE.Object3D) {
  obj.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) {
      const mesh = child as THREE.Mesh;
      mesh.geometry?.dispose();
      if (Array.isArray(mesh.material)) {
        mesh.material.forEach(disposeMaterial);
      } else if (mesh.material) {
        disposeMaterial(mesh.material);
      }
    }
  });
}

/** Switches wireframe on the model's own materials in place (no clones to leak). */
function setWireframe(object: THREE.Object3D, enabled: boolean) {
  object.traverse((child) => {
    if (!(child as THREE.Mesh).isMesh) return;
    const mesh = child as THREE.Mesh;
    const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const m of materials) {
      if (m && 'wireframe' in m) (m as THREE.MeshStandardMaterial).wireframe = enabled;
    }
  });
}

function countStats(object: THREE.Object3D) {
  let verts = 0;
  let tris = 0;
  object.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) {
      const geom = (child as THREE.Mesh).geometry;
      if (geom) {
        if (geom.index) {
          tris += geom.index.count / 3;
        } else if (geom.attributes.position) {
          tris += geom.attributes.position.count / 3;
        }
        if (geom.attributes.position) {
          verts += geom.attributes.position.count;
        }
      }
    }
  });
  return { vertices: Math.round(verts), triangles: Math.round(tris) };
}

export function ModelViewer3D({
  modelData,
  assetName = '3D Asset',
  className = 'w-full h-full min-h-[260px]',
  emptyMessage = 'No 3D model yet',
  overlayData = null,
}: ModelViewer3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const currentModelRef = useRef<THREE.Object3D | null>(null);
  const overlayRef = useRef<THREE.Object3D | null>(null);
  // Scale and offset that fit the model's real-world size into the view; the overlay shares them
  const fitRef = useRef<{ scale: number; position: THREE.Vector3 } | null>(null);
  const [realSize, setRealSize] = useState<THREE.Vector3 | null>(null);
  const centerYRef = useRef(0.8);
  const gridHelperRef = useRef<THREE.GridHelper | null>(null);
  const animFrameIdRef = useRef<number | null>(null);
  // The scene is only re-rendered when something changed (see the render loop)
  const needsRenderRef = useRef(true);

  const [wireframe, setWireframeState] = useState(false);
  const wireframeRef = useRef(wireframe);
  const [autoRotate, setAutoRotate] = useState(false);
  const [showGrid, setShowGrid] = useState(true);
  const [stats, setStats] = useState<{ vertices: number; triangles: number }>({
    vertices: 0,
    triangles: 0,
  });
  const [isLoading, setIsLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const requestRender = () => {
    needsRenderRef.current = true;
  };

  const handleToggleWireframe = () => {
    const next = !wireframe;
    wireframeRef.current = next;
    setWireframeState(next);
    if (currentModelRef.current) setWireframe(currentModelRef.current, next);
    requestRender();
  };

  const handleResetCamera = () => {
    if (!cameraRef.current || !controlsRef.current) return;
    cameraRef.current.position.set(2.5, 2, 3);
    controlsRef.current.target.set(0, centerYRef.current, 0);
    controlsRef.current.update();
    requestRender();
  };

  // Scene initialization
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 300;
    const height = container.clientHeight || 260;

    // Scene
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xc9d2de);
    sceneRef.current = scene;

    // Camera
    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    camera.position.set(2.6, 2.2, 3.2);
    cameraRef.current = camera;

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.display = 'block';
    renderer.toneMapping = THREE.NeutralToneMapping;
    renderer.toneMappingExposure = 1.7;

    // PBR metals need a reflected environment as well as direct lighting.
    const room = new RoomEnvironment();
    const pmrem = new THREE.PMREMGenerator(renderer);
    const environment = pmrem.fromScene(room, 0.07);
    scene.environment = environment.texture;
    scene.environmentIntensity = 1.4;
    room.dispose();
    pmrem.dispose();

    container.appendChild(renderer.domElement);

    // Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.maxPolarAngle = Math.PI / 2 + 0.1; // Don't go deep below ground
    controls.target.set(0, 1.0, 0);
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 1.5;
    controlsRef.current = controls;

    const fill = new THREE.HemisphereLight(0xffffff, 0xe7edf5, 2.5);
    scene.add(fill);
    for (const [x, z] of [[5, 5], [-5, 5], [-5, -5], [5, -5]]) {
      const light = new THREE.DirectionalLight(0xffffff, 0.9);
      light.position.set(x, 4, z);
      scene.add(light);
    }

    // Subtle Grid Helper
    const grid = new THREE.GridHelper(6, 12, 0x8c9aad, 0xaab7c8);
    grid.position.y = 0;
    gridHelperRef.current = grid;
    if (showGrid) scene.add(grid);

    // Render loop: controls.update() reports camera movement (user input, damping,
    // auto-rotate); an idle viewer issues no draw calls, leaving the GPU to geometry/LLM work
    const animate = () => {
      animFrameIdRef.current = requestAnimationFrame(animate);
      const moved = controls.update();
      if (moved || needsRenderRef.current) {
        needsRenderRef.current = false;
        renderer.render(scene, camera);
      }
    };
    animate();

    // Resize Observer
    const handleResize = () => {
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (!w || !h) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      needsRenderRef.current = true;
    };

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      if (animFrameIdRef.current) cancelAnimationFrame(animFrameIdRef.current);
      controls.dispose();
      disposeObject(scene);
      environment.dispose();
      grid.dispose();
      renderer.dispose();
      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
      scene.clear();
      currentModelRef.current = null;
      overlayRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Update autoRotate
  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
    }
  }, [autoRotate]);

  // Update Grid visibility
  useEffect(() => {
    if (!sceneRef.current || !gridHelperRef.current) return;
    if (showGrid) {
      sceneRef.current.add(gridHelperRef.current);
    } else {
      sceneRef.current.remove(gridHelperRef.current);
    }
    requestRender();
  }, [showGrid]);

  const placeOverlay = (overlay: THREE.Object3D) => {
    const fit = fitRef.current;
    overlay.visible = fit !== null;
    if (fit) {
      overlay.scale.setScalar(fit.scale);
      overlay.position.copy(fit.position);
    }
  };

  // Center and normalize model in scene
  const fitModelToView = (model: THREE.Object3D) => {
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());

    const maxDim = Math.max(size.x, size.y, size.z);
    setRealSize(maxDim > 0 ? size.clone() : null);
    if (maxDim > 0 && cameraRef.current && controlsRef.current) {
      const scale = 2.0 / maxDim;
      model.scale.setScalar(scale);
      model.position.set(-center.x * scale, -box.min.y * scale, -center.z * scale);
      fitRef.current = { scale, position: model.position.clone() };
      if (overlayRef.current) placeOverlay(overlayRef.current);
      centerYRef.current = size.y * scale * 0.5;

      // Adjust camera distance
      cameraRef.current.position.set(2.5, 2.0, 3.0);
      controlsRef.current.target.set(0, centerYRef.current, 0);
      controlsRef.current.update();
    }
  };

  // Load the model whenever (and only when) its bytes change
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    let cancelled = false;

    // Remove and dispose existing model
    if (currentModelRef.current) {
      scene.remove(currentModelRef.current);
      disposeObject(currentModelRef.current);
      currentModelRef.current = null;
    }
    fitRef.current = null;
    setRealSize(null);
    if (overlayRef.current) overlayRef.current.visible = false;

    setLoadError(null);
    requestRender();

    if (modelData && modelData.byteLength > 0) {
      setIsLoading(true);
      new GLTFLoader().parse(
        modelData,
        '',
        (gltf) => {
          const model = new THREE.Group();
          model.add(gltf.scene);
          // A newer model (or unmount) superseded this parse while it was running
          if (cancelled) {
            disposeObject(model);
            return;
          }
          setIsLoading(false);
          scene.add(model);
          currentModelRef.current = model;
          fitModelToView(model);
          setStats(countStats(model));
          if (wireframeRef.current) setWireframe(model, true);
          requestRender();
        },
        (err) => {
          if (cancelled) return;
          console.error('GLTF load failed:', err);
          setIsLoading(false);
          setStats({ vertices: 0, triangles: 0 });
          setLoadError(err instanceof Error ? err.message : String(err));
        }
      );
    } else {
      setIsLoading(false);
      setStats({ vertices: 0, triangles: 0 });
    }

    return () => {
      cancelled = true;
    };
  }, [modelData]);

  // Draw the overlay (collision hulls) as a wireframe in the model's space
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    let cancelled = false;
    if (overlayRef.current) {
      scene.remove(overlayRef.current);
      disposeObject(overlayRef.current);
      overlayRef.current = null;
      requestRender();
    }
    if (overlayData && overlayData.byteLength > 0) {
      new GLTFLoader().parse(overlayData, '', (gltf) => {
        if (cancelled) {
          disposeObject(gltf.scene);
          return;
        }
        const overlay = new THREE.Group();
        gltf.scene.traverse((child) => {
          const mesh = child as THREE.Mesh;
          if (!mesh.isMesh) return;
          if (Array.isArray(mesh.material)) mesh.material.forEach(disposeMaterial);
          else mesh.material?.dispose();
          mesh.material = new THREE.MeshBasicMaterial({
            color: 0x4fd1a5, wireframe: true, transparent: true, opacity: 0.8, depthTest: false,
          });
          mesh.renderOrder = 1;
        });
        overlay.add(gltf.scene);
        placeOverlay(overlay);
        scene.add(overlay);
        overlayRef.current = overlay;
        requestRender();
      }, (err) => console.error('Collision overlay failed to load:', err));
    }
    return () => {
      cancelled = true;
    };
  }, [overlayData]);

  const hasModel = Boolean(modelData && modelData.byteLength > 0);

  return (
    <div className={`relative group overflow-hidden select-none bg-obsidian ${className}`}>
      {/* Three.js canvas container */}
      <div ref={containerRef} className="w-full h-full min-h-[240px]" />

      {/* Loading & Error Overlays */}
      {isLoading && (
        <div className="absolute inset-0 bg-obsidian/75 backdrop-blur-xs flex items-center justify-center pointer-events-none">
          <div className="flex flex-col items-center gap-2 text-gold">
            <RefreshCw className="h-6 w-6 animate-spin" />
            <span className="text-xs font-mono tracking-wider">LOADING 3D MESH...</span>
          </div>
        </div>
      )}

      {!isLoading && (!hasModel || loadError) && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none p-6">
          <div className="text-center space-y-1">
            <Box className="h-6 w-6 text-stone mx-auto" />
            <p className="text-xs font-mono text-marble-dim">
              {loadError ? 'Could not load the model file' : emptyMessage}
            </p>
            {loadError && <p className="text-[10px] font-mono text-crimson break-all">{loadError}</p>}
          </div>
        </div>
      )}

      {/* Stats pill - Top Left */}
      <div className="pointer-events-none absolute left-2 top-2 flex items-center gap-2">
        <div className="flex items-center gap-1.5 rounded-md border border-white/10 bg-obsidian/80 px-2 py-1 font-mono text-[10px] text-marble-dim backdrop-blur-xs">
          <Box className="h-3 w-3 text-stone" />
          <span>{stats.triangles.toLocaleString()} tris</span>
          <span className="text-stone">·</span>
          <span>{stats.vertices.toLocaleString()} verts</span>
          {realSize && (
            <>
              <span className="text-stone">·</span>
              <span title="Width × depth × height in meters">
                {realSize.x.toFixed(2)} × {realSize.z.toFixed(2)} × {realSize.y.toFixed(2)} m
              </span>
            </>
          )}
        </div>
      </div>

      {/* Control Buttons - Top Right */}
      <div className="absolute right-2 top-2 flex items-center gap-1 rounded-md border border-white/10 bg-obsidian/85 p-1 backdrop-blur-xs">
        <button
          type="button"
          onClick={handleToggleWireframe}
          title={wireframe ? 'Shaded View' : 'Wireframe View'}
          className={`flex h-7 w-7 items-center justify-center rounded text-xs transition-colors ${
            wireframe
              ? 'bg-gold text-obsidian font-semibold'
              : 'text-marble-dim hover:bg-white/[0.08] hover:text-marble'
          }`}
        >
          <Eye className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={() => setAutoRotate(!autoRotate)}
          title={autoRotate ? 'Pause Rotation' : 'Auto Rotate'}
          className={`flex h-7 w-7 items-center justify-center rounded text-xs transition-colors ${
            autoRotate
              ? 'bg-white/[0.1] text-gold-light'
              : 'text-marble-dim hover:bg-white/[0.08] hover:text-marble'
          }`}
        >
          <RotateCw className={`h-3.5 w-3.5 ${autoRotate ? 'animate-spin' : ''}`} />
        </button>

        <button
          type="button"
          onClick={() => setShowGrid(!showGrid)}
          title={showGrid ? 'Hide Floor Grid' : 'Show Floor Grid'}
          className={`flex h-7 w-7 items-center justify-center rounded text-xs transition-colors ${
            showGrid
              ? 'bg-white/[0.1] text-gold-light'
              : 'text-marble-dim hover:bg-white/[0.08] hover:text-marble'
          }`}
        >
          <GridIcon className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={handleResetCamera}
          title="Reset Camera Target"
          className="flex h-7 w-7 items-center justify-center rounded text-xs text-marble-dim transition-colors hover:bg-white/[0.08] hover:text-marble"
        >
          <RefreshCw className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Bottom Model Label */}
      <div className="pointer-events-none absolute bottom-2 left-2 right-2 flex items-center justify-between">
        <span className="max-w-[70%] truncate rounded border border-white/10 bg-obsidian/75 px-2 py-0.5 font-mono text-[10px] text-marble-dim">
          {assetName}
        </span>
      </div>
    </div>
  );
}
