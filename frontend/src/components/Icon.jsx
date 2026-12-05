import React from 'react';

const paths = {
  card: <><rect x="3" y="5" width="18" height="14" rx="2" /><path d="M3 10h18" /></>,
  lock: <><rect x="5" y="10" width="14" height="11" rx="2" /><path d="M8 10V7a4 4 0 0 1 8 0v3" /></>,
  atm: <><rect x="2" y="3" width="20" height="6" rx="1" /><path d="M5 9h14M7 9v12h10V9M10 17h4" /></>,
  bank: <><path d="m2 9 10-6 10 6H2ZM5 12v7m7-7v7m7-7v7M2 22h20" /></>,
  shield: <><path d="M12 2c3 2 6 3 9 4v6c0 5-4 9-9 11-5-2-9-6-9-11V6c3-1 6-2 9-4Z" /><path d="m6.5 10 5.5-3 5.5 3h-11ZM8 12v5m4-5v5m4-5v5M6.5 19h11" /></>,
  send: <><path d="m3 3 19 9-19 9 4-9-4-9ZM7 12h15" /></>,
  plus: <path d="M12 5v14M5 12h14" />,
  check: <path d="m5 12 4 4L19 6" />,
  info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v6m0-10v.1" /></>,
  arrow: <path d="M5 12h14m-5-5 5 5-5 5" />,
  refresh: <><path d="M20 7v5h-5M4 17v-5h5" /><path d="M6 7a7 7 0 0 1 12-1l2 3M4 15l2 3a7 7 0 0 0 12-1" /></>,
};

export default function Icon({ name, size = 20, className = '' }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" className={className}>{paths[name] || paths.info}</svg>;
}
