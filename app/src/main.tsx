import React from 'react';
import ReactDOM from 'react-dom/client';
import { RouterProvider } from 'react-router-dom';
import { router } from './router';
// Fonts ship with the app (the CSP blocks third-party font hosts, and the desktop app must
// render the same offline); each script subset is only fetched when its characters appear
import '@fontsource-variable/inter';
import '@fontsource-variable/cinzel';
import './styles/globals.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <RouterProvider router={router} />
  </React.StrictMode>,
);
