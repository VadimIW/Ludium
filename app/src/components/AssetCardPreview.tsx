import { useEffect, useRef, useState } from "react";
import { AssetArt } from "@/components/roman/AssetArt";
import { api, type Asset, type AssetReference } from "@/lib/api";

function referencePriority(reference: AssetReference) {
  const viewPriority = reference.view === "front" ? 0 : reference.view ? 2 : 1;
  return viewPriority + (reference.status === "Approved" ? 0 : 3);
}

export function AssetCardPreview({ asset, referenceRevision }: {
  asset: Asset;
  referenceRevision: string;
}) {
  const container = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [image, setImage] = useState<string>();

  useEffect(() => {
    if (!container.current) return;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      setVisible(true);
      observer.disconnect();
    }, { rootMargin: "160px" });
    observer.observe(container.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!visible) return;
    let cancelled = false;

    const loadPreview = async () => {
      const references = await api.references.list(asset.id).catch(() => []);
      const candidates = references
        .filter((reference) => reference.status !== "Rejected")
        .reverse()
        .sort((a, b) => referencePriority(a) - referencePriority(b));

      for (const reference of candidates) {
        if (cancelled) return;
        try {
          const src = await api.references.getImageData(reference.id);
          if (!src || cancelled) continue;
          const preview = new Image();
          preview.src = src;
          await preview.decode();
          if (!cancelled) setImage(src);
          return;
        } catch {
          // A deleted or unreadable file should not hide the next available preview.
        }
      }

      if (!cancelled) setImage(undefined);
    };

    void loadPreview();
    return () => { cancelled = true; };
  }, [asset.id, asset.updated_at, referenceRevision, visible]);

  return (
    <div ref={container}>
      <AssetArt category={asset.category} image={image} className="aspect-[4/3]" />
    </div>
  );
}
