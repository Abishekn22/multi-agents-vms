import React from 'react';

const Display = ({ value }) => {
  return (
    <div className="bg-gray-800 text-white font-mono text-right py-4 px-6 rounded-lg mb-4 overflow-hidden">
      <div className="text-xl min-h-[1.5em]">{value}</div>
    </div>
  );
};

export default Display;