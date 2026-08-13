export const CROP_INFO = {
  potato: {
    name: 'Potato',
    emoji: '🥔',
    accent: '#facc15',
    diseases: ['Early Blight', 'Late Blight', 'Healthy'],
  },
  tomato: {
    name: 'Tomato',
    emoji: '🍅',
    accent: '#ef4444',
    diseases: [
      'Bacterial Spot', 'Early Blight', 'Late Blight', 'Leaf Mold',
      'Septoria Leaf Spot', 'Two Spotted Spider Mite', 'Target Spot',
      'Mosaic Virus', 'Yellow Leaf Curl Virus', 'Healthy',
    ],
  },
  pepper: {
    name: 'Pepper (Bell)',
    emoji: '🌶️',
    accent: '#22c55e',
    diseases: ['Bacterial Spot', 'Healthy'],
  },
  rice: {
    name: 'Rice',
    emoji: '🌾',
    accent: '#a16207',
    diseases: ['Bacterial Blight', 'Blast', 'Brown Spot', 'Tungro'],
  },
}

export const confidenceColor = (level) => {
  switch (level) {
    case 'high': return { bg: '#dcfce7', text: '#166534', border: '#bbf7d0', label: 'High confidence' }
    case 'moderate': return { bg: '#fef9c3', text: '#854d0e', border: '#fef08a', label: 'Moderate confidence' }
    default: return { bg: '#fee2e2', text: '#991b1b', border: '#fecaca', label: 'Low confidence' }
  }
}

export const formatConfidence = (v) =>
  `${Math.round((Number(v) || 0) * 100)}%`
