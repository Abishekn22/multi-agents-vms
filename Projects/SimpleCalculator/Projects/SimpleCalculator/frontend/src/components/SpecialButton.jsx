import React from 'react';

const SpecialButton = ({ label, onClick, className = '' }) => {
  return (
    <button 
      className={`bg-red-500 hover:bg-red-600 text-white font-bold py-4 px-6 rounded-lg transition duration-150 ease-in-out transform hover:scale-105 active:scale-95 ${className}`}
      onClick={onClick}
    >
      {label}
    </button>
  );
};

export default SpecialButton;