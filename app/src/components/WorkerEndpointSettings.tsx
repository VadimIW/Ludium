import { useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { api, type WorkerModelStatus } from '@/lib/api';

type Props = {
  worker: 'geometry' | 'image_gen' | 'multi_view';
  label: string;
  endpoint: string;
  defaultEndpoint: string;
  savedEndpoints: string[];
  onChange: (endpoint: string) => void;
};

type Probe = { endpoint: string; model?: WorkerModelStatus; error?: string };

export function WorkerEndpointSettings({
  worker, label, endpoint, defaultEndpoint, savedEndpoints, onChange,
}: Props) {
  const [probe, setProbe] = useState<Probe>();
  const address = endpoint.trim() || defaultEndpoint;
  const current = probe?.endpoint === address ? probe : undefined;
  const checking = !!current && !current.model && !current.error;

  const check = async () => {
    const request = { endpoint: address };
    setProbe(request);
    try {
      const model = await api.settings.probeWorkerModel(worker, address);
      setProbe((previous) => previous === request ? { ...request, model } : previous);
    } catch (error) {
      setProbe((previous) => previous === request ? { ...request, error: String(error) } : previous);
    }
  };

  return (
    <div className="space-y-2.5 rounded-md border border-white/[0.08] bg-obsidian p-4">
      <label htmlFor={`${worker}-endpoint`} className="block text-xs font-medium text-marble">
        {label}
      </label>
      <div className="flex flex-wrap gap-2 sm:flex-nowrap">
        <Input
          id={`${worker}-endpoint`}
          value={endpoint}
          onChange={(e) => onChange(e.target.value)}
          placeholder={defaultEndpoint}
          className="min-w-0 flex-1 font-mono text-xs"
        />
        <Button type="button" variant="secondary" size="sm" onClick={check} disabled={checking}>
          <RefreshCw className={`h-3.5 w-3.5 ${checking ? 'animate-spin' : ''}`} />
          {checking ? 'Checking…' : 'Check model'}
        </Button>
      </div>
      {savedEndpoints.length > 0 && (
        <select
          aria-label={`Saved ${label} addresses`}
          className="field h-8 w-full py-0 font-mono text-xs"
          value=""
          onChange={(e) => onChange(e.target.value)}
        >
          <option value="" disabled>Choose a saved address</option>
          {savedEndpoints.map((url) => <option key={url} value={url}>{url}</option>)}
        </select>
      )}
      {current?.model && (
        <div role="status" className="space-y-0.5 break-words text-xs text-marble-dim">
          <p className="font-medium text-marble">{current.model.model_name}</p>
          {current.model.model_revision && <p className="font-mono text-[11px]">Revision {current.model.model_revision}</p>}
          {typeof current.model.model_downloaded === 'boolean' && (
            <p>{current.model.model_downloaded ? 'Weights cached' : 'Weights pending'}</p>
          )}
          {typeof current.model.gpu_available === 'boolean' && (
            <p>{current.model.gpu_available ? 'GPU available' : 'GPU unavailable'}</p>
          )}
        </div>
      )}
      {current?.error && <p role="alert" className="break-words text-xs text-crimson-light">{current.error}</p>}
    </div>
  );
}
