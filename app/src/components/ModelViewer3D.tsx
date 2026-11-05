import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { Eye, RotateCw, Grid as GridIcon, Box, RefreshCw } from 'lucide-react';

interface ModelViewer3DProps {
  /** Raw GLB bytes of the model to show */
  modelData?: ArrayBuffer | null;
  assetName?: string;
  className?: string;
  /** Shown when there is no model to display */
  emptyMessage?: string;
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
}: ModelViewer3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const currentModelRef = useRef<THREE.Object3D | null>(null);
  const gridHelperRef = useRef<THREE.GridHelper | null>(null);
  const animFrameIdRef = useRef<number | null>(null);
  // The scene is only re-rendered when something changed (see the render loop)
  const needsRenderRef = useRef(true);

  const [wireframe, setWireframeState] = useState(false);
  const wireframeRef = useRef(wireframe);
  const [autoRotate, setAutoRotate] = useState(true);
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
    if (rendererRef.current) rendererRef.current.shadowMap.needsUpdate = true;
    requestRender();
  };

  const handleResetCamera = () => {
    if (!cameraRef.current || !controlsRef.current) return;
    cameraRef.current.position.set(2.5, 2, 3);
    controlsRef.current.target.set(0, 0.8, 0);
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
    scene.background = new THREE.Color(0x0a0a0c); // Obsidian dark
    sceneRef.current = scene;

    // Camera
    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    camera.position.set(2.6, 2.2, 3.2);
    cameraRef.current = camera;

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    // Lights and model never move relative to each other (only the camera orbits), so the
    // shadow map is re-rendered only when the model changes, not on every frame
    renderer.shadowMap.autoUpdate = false;
    renderer.shadowMap.needsUpdate = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;

    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.maxPolarAngle = Math.PI / 2 + 0.1; // Don't go deep below ground
    controls.target.set(0, 1.0, 0);
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 1.5;
    controlsRef.current = controls;

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xfff0dd, 1.2);
    scene.add(ambientLight);

    const mainLight = new THREE.DirectionalLight(0xfffaed, 2.2);
    mainLight.position.set(5, 8, 4);
    mainLight.castShadow = true;
    mainLight.shadow.mapSize.width = 1024;
    mainLight.shadow.mapSize.height = 1024;
    scene.add(mainLight);

    const rimLight = new THREE.DirectionalLight(0xb45309, 1.5); // Warm bronze rim
    rimLight.position.set(-4, 3, -4);
    scene.add(rimLight);

    const softFill = new THREE.DirectionalLight(0x78716c, 0.8);
    softFill.position.set(0, -3, 2);
    scene.add(softFill);

    // Subtle Grid Helper
    const grid = new THREE.GridHelper(6, 12, 0xd4af37, 0x27272a);
    grid.position.y = 0;
    gridHelperRef.current = grid;
    if (showGrid) scene.add(grid);

    // Render loop: controls.update() reports camera movement (user input, damping,
    // auto-rotate); an idle viewer issues no draw calls, leaving the GPU to TRELLIS/LLM work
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
      renderer.setSize(w, h);
      needsRenderRef.current = true;
    };

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    return () => {
      resizeObserver.disconnect();
      if (animFrameIdRef.current) cancelAnimationFrame(animFrameIdRef.current);
      controls.dispose();
      disposeObject(scene);
      renderer.dispose();
      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
      scene.clear();
      currentModelRef.current = null;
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

  // Center and normalize model in scene
  const fitModelToView = (model: THREE.Object3D) => {
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());

    // Reposition to sit on grid y=0
    model.position.x -= center.x;
    model.position.y -= box.min.y;
    model.position.z -= center.z;

    const maxDim = Math.max(size.x, size.y, size.z);
    if (maxDim > 0 && cameraRef.current && controlsRef.current) {
      const scale = 2.0 / maxDim;
      model.scale.setScalar(scale);

      // Adjust camera distance
      cameraRef.current.position.set(2.5, 2.0, 3.0);
      controlsRef.current.target.set(0, 1.0, 0);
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

    setLoadError(null);
    requestRender();

    if (modelData && modelData.byteLength > 0) {
      setIsLoading(true);
      new GLTFLoader().parse(
        modelData,
        '',
        (gltf) => {
          const model = gltf.scene;
          // A newer model (or unmount) superseded this parse while it was running
          if (cancelled) {
            disposeObject(model);
            return;
          }
          setIsLoading(false);
          model.traverse((child) => {
            if ((child as THREE.Mesh).isMesh) {
              child.castShadow = true;
              child.receiveShadow = true;
            }
          });
          scene.add(model);
          currentModelRef.current = model;
          fitModelToView(model);
          setStats(countStats(model));
          if (wireframeRef.current) setWireframe(model, true);
          if (rendererRef.current) rendererRef.current.shadowMap.needsUpdate = true;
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelData]);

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
      <div className="absolute top-2 left-2 flex items-center gap-2 pointer-events-none">
        <div className="px-2 py-1 rounded bg-obsidian/80 border border-bronze/30 text-[10px] font-mono text-marble-dim backdrop-blur-xs flex items-center gap-1.5 shadow-sm">
          <Box className="h-3 w-3 text-gold" />
          <span>{stats.triangles.toLocaleString()} Tris</span>
          <span className="text-stone">|</span>
          <span>{stats.vertices.toLocaleString()} Verts</span>
        </div>
      </div>

      {/* Control Buttons - Top Right */}
      <div className="absolute top-2 right-2 flex items-center gap-1.5 bg-obsidian/85 p-1 rounded-md border border-bronze/30 backdrop-blur-xs shadow-md">
        <button
          type="button"
          onClick={handleToggleWireframe}
          title={wireframe ? 'Shaded View' : 'Wireframe View'}
          className={`h-7 w-7 rounded flex items-center justify-center text-xs transition-colors ${
            wireframe
              ? 'bg-gold text-obsidian font-bold'
              : 'text-marble-dim hover:text-gold hover:bg-obsidian-light'
          }`}
        >
          <Eye className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={() => setAutoRotate(!autoRotate)}
          title={autoRotate ? 'Pause Rotation' : 'Auto Rotate'}
          className={`h-7 w-7 rounded flex items-center justify-center text-xs transition-colors ${
            autoRotate
              ? 'bg-bronze/40 text-gold'
              : 'text-marble-dim hover:text-gold hover:bg-obsidian-light'
          }`}
        >
          <RotateCw className={`h-3.5 w-3.5 ${autoRotate ? 'animate-spin' : ''}`} />
        </button>

        <button
          type="button"
          onClick={() => setShowGrid(!showGrid)}
          title={showGrid ? 'Hide Floor Grid' : 'Show Floor Grid'}
          className={`h-7 w-7 rounded flex items-center justify-center text-xs transition-colors ${
            showGrid
              ? 'bg-bronze/40 text-gold'
              : 'text-marble-dim hover:text-gold hover:bg-obsidian-light'
          }`}
        >
          <GridIcon className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={handleResetCamera}
          title="Reset Camera Target"
          className="h-7 w-7 rounded flex items-center justify-center text-xs text-marble-dim hover:text-gold hover:bg-obsidian-light transition-colors"
        >
          <RefreshCw className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Bottom Model Label */}
      <div className="absolute bottom-2 left-2 right-2 flex justify-between items-center pointer-events-none">
        <span className="text-[10px] font-mono text-stone bg-obsidian/70 px-2 py-0.5 rounded border border-bronze/20 truncate max-w-[70%]">
          {assetName}
        </span>
      </div>
    </div>
  );
}
